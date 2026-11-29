"""Compact reranker trained on all shards with impression- and position-matched negatives.

python -I src/matched_rank.py --name matched_full_v1
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protocol import report

DATA = ROOT / "data" / "competition"
FIELDS = [f"f{i}" for i in range(1, 6)]
HISTORY = 16
NEGATIVES = 7


def vectors(split):
    folder = DATA / split / "item_embeddings"
    shape = json.loads((folder / "data.meta").read_text())["shape"]
    return np.memmap(folder / "data.memmap", mode="r", dtype="int8", shape=tuple(shape))


def pack(path, training, rng):
    cols = ["feed_id", "timestamp", "user_embedding", "category_id", "item_id__embedding_idx", *FIELDS,
            "history__item_id__embedding_idx", "history__category_id", "history__event_type", "history__event_source"]
    cols += ["pos", "target"] if training else ["item_id"]
    if not training and "target" in pl.read_parquet_schema(path):
        cols.append("target")
    df = pl.read_parquet(path, columns=cols)
    sizes = df["category_id"].list.len().to_numpy().astype(np.int64)
    starts = np.cumsum(sizes) - sizes
    group = np.repeat(np.arange(len(df)), sizes)
    def flat(key):
        return df[key].explode().to_numpy()
    f = np.stack([flat(k) for k in FIELDS], axis=-1)
    mean = np.add.reduceat(f, starts, axis=0) / sizes[:, None]
    square = np.add.reduceat(f*f, starts, axis=0) / sizes[:, None]
    sd = np.sqrt(np.maximum(square - mean*mean, .0001))
    norm = ((f - mean[group]) / sd[group]).clip(-6, 6).astype(np.float32)
    feeds = np.arange(len(df))
    if training:
        y = flat("target")
        positives = np.flatnonzero(y)
        counts = np.add.reduceat(y.astype(np.int32), starts)
        feeds = np.flatnonzero((counts > 0) & (counts < sizes))
        begin = np.cumsum(counts) - counts
        chosen = positives[begin[feeds] + (rng.random(len(feeds)) * counts[feeds]).astype(int)]
        center = np.zeros(len(df), np.int32)
        pos = flat("pos").astype(np.int32)
        center[feeds] = pos[chosen]
        near = np.exp(-np.abs(pos - center[group]) / 6.) * (y == 0)
        mass = np.add.reduceat(near, starts)
        rate = .5 / np.maximum(1, (sizes - counts)[group]) + .5 * near / np.maximum(mass[group], 1e-15)
        priority = np.where(y == 0, rng.exponential(size=len(y)) / rate, np.inf)
        order = np.lexsort((priority, group))
        j = np.arange(NEGATIVES)
        good = j[None] < (sizes[feeds] - counts[feeds])[:, None]
        negatives = order[starts[feeds, None] + np.minimum(j, (sizes[feeds] - 1)[:, None])]
        take = np.column_stack((chosen, negatives))
        mask = np.column_stack((np.ones(len(feeds), bool), good))
    else:
        take = np.arange(len(group))
        mask = np.ones(len(group), bool)
    out = {"idx": flat("item_id__embedding_idx")[take], "cat": flat("category_id")[take],
           "f": np.concatenate((f[take], norm[take]), -1).astype("float16"), "mask": mask,
           "user": np.asarray(df["user_embedding"].to_list(), np.int8)[feeds]}
    for src, dst, fill, dtype in [("item_id__embedding_idx","hist",-1,np.int32),("category_id","hc",0,np.int8),
                                   ("event_type","ht",0,np.int8),("event_source","hs",0,np.int8)]:
        series = df["history__"+src].list.head(HISTORY)
        ln = series.list.len().to_numpy()
        a = np.full((len(df),HISTORY),fill,dtype)
        a[np.arange(HISTORY)[None] < ln[:,None]] = series.explode().drop_nulls().to_numpy()
        out[dst] = a[feeds]
    if not training:
        out.update(group=group, feed_id=df["feed_id"].to_numpy()[group], item_id=flat("item_id"),
                   timestamp=df["timestamp"].to_numpy()[group])
        if "target" in cols:
            out["y"] = flat("target")
    return out


class MatchedRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.item = nn.Linear(128,64)
        self.user = nn.Linear(128,64)
        self.category = nn.Embedding(64,12)
        self.event = nn.Embedding(16,8)
        self.source = nn.Embedding(32,8)
        self.age = nn.Embedding(HISTORY,8)
        self.history = nn.Linear(100,64)
        self.query = nn.Linear(76,64)
        self.scorer = nn.Sequential(nn.Linear(64*5+12+10+6,160),nn.LayerNorm(160),nn.GELU(),
                                    nn.Dropout(.1),nn.Linear(160,64),nn.GELU(),nn.Linear(64,1))

    def forward(self, b):
        c = F.normalize(b["cv"].float(),dim=-1)
        h = F.normalize(b["hv"].float(),dim=-1)
        u = F.normalize(b["user"].float(),dim=-1)
        ce = self.item(c*10)
        ue = self.user(u*10)[:,None].expand_as(ce)
        cc = self.category(b["cat"].long())
        age = self.age(torch.arange(HISTORY,device=h.device))[None].expand(h.shape[0],-1,-1)
        hist = self.history(torch.cat([self.item(h*10),self.category(b["hc"].long()),
                                      self.event(b["ht"].long()),self.source(b["hs"].long()),age],-1))
        sim = c @ h.transpose(1,2)
        valid = b["ok"][:,None]
        logits = self.query(torch.cat([ce,cc],-1)) @ hist.transpose(1,2) / 8 + 4*sim
        weights = logits.masked_fill(~valid,-1e4).softmax(-1) * valid
        interest = weights @ hist
        match = (b["hc"][:,None]==b["cat"][:,:,None]) & valid
        raw = torch.stack([(c*u[:,None]).sum(-1), sim.masked_fill(~valid,-1).amax(-1),
                           sim[:,:,:4].masked_fill(~valid[:,:,:4],-1).amax(-1),
                           sim.masked_fill(~match,-1).amax(-1), match.float().mean(-1),
                           b["cv"].float().norm(dim=-1)/256],-1)
        return self.scorer(torch.cat([ce,ue,interest,ce*ue,ce*interest,cc,b["f"].float(),raw],-1)).squeeze(-1)


def batch(d, rows, feed, emb):
    ci = d["idx"][rows]
    if ci.ndim==1:
        ci = ci[:,None]
    hi = d["hist"][feed]
    def get(ix):
        a = emb[np.maximum(ix,0)].copy()
        a[ix<0] = 0
        return torch.from_numpy(a).cuda()
    b = {k: torch.from_numpy(d[k][feed]).cuda() for k in ("user","ht","hs","hc")}
    b.update(cv=get(ci), hv=get(hi), ok=torch.from_numpy(hi>=0).cuda())
    for k in ("cat","f","mask"):
        a = d[k][rows]
        if d["idx"].ndim==1:
            a=a[:,None]
        b[k]=torch.from_numpy(a).cuda()
    return b


@torch.inference_mode()
def predict(model, split, emb):
    model.eval()
    frames=[]
    for path in sorted((DATA/split/"impressions").glob("*.parquet")):
        d=pack(path,False,None)
        scores=[]
        for start in range(0,len(d["idx"]),1024):
            rows=slice(start,start+1024)
            b=batch(d,rows,d["group"][rows],emb)
            with torch.autocast("cuda",dtype=torch.float16):
                scores.append(model(b)[:,0].float().cpu().numpy())
        frames.append(pl.DataFrame({k:d[k] for k in ("feed_id","item_id","timestamp","y") if k in d})
                      .with_columns(pred=pl.Series(np.concatenate(scores))))
    return pl.concat(frames)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",required=True)
    ap.add_argument("--parts",type=int,default=512)
    ap.add_argument("--seed",type=int,default=972)
    a=ap.parse_args()
    out=ROOT/"runs"/a.name
    out.mkdir(exist_ok=True)
    if (out/"test_pred.parquet").exists():
        raise FileExistsError(f"Finished run already exists: {out}")
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    torch.set_num_threads(2)
    model=MatchedRanker().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    scaler=torch.amp.GradScaler()
    files=sorted((DATA/"train/impressions").glob("*.parquet"))
    files=[files[i] for i in rng.permutation(len(files))[:a.parts]]
    emb=vectors("train")
    val_emb=vectors("val")
    best=-1.
    history=[]
    feeds=0
    t0=time.monotonic()
    progress = out/"progress.pt"
    completed = 0
    if progress.exists():
        state = torch.load(progress, weights_only=False, map_location="cpu")
        if state["config"] != vars(a):
            raise ValueError("Saved run configuration differs")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = state["rng"]
        torch.cuda.set_rng_state(state["cuda_rng"])
        completed, feeds = state["part"], state["feeds"]
        history, best = state["history"], state["best"]
    for i,path in enumerate(files[completed:],completed+1):
        d=pack(path,True,rng)
        feeds+=len(d["user"])
        model.train()
        ids=rng.permutation(len(d["user"]))
        for rows in np.array_split(ids,max(1,int(np.ceil(len(ids)/384)))):
            b=batch(d,rows,rows,emb)
            with torch.autocast("cuda",dtype=torch.float16):
                score=model(b).float().masked_fill(~b["mask"],-1e4)
                loss=-score.log_softmax(-1)[:,0].mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        lr=.0002+.0013*(1+np.cos(np.pi*i/len(files)))/2
        for group in opt.param_groups:
            group["lr"]=lr
        if i%32==0:
            print(f"{i}/{len(files)} parts, {feeds} feeds, {time.monotonic()-t0:.0f}s",flush=True)
        if i in {max(1,len(files)//4),max(1,len(files)//2),len(files)}:
            pred=predict(model,"val",val_emb)
            measured=report(*(pred[k].to_numpy() for k in ("feed_id","y","pred","timestamp")))
            history.append({"parts":i,**measured})
            print(history[-1],flush=True)
            if measured["early"]>best:
                best=measured["early"]
                torch.save(model.state_dict(),out/"model.pt")
                pred.select("feed_id","item_id","pred").write_parquet(out/"val_pred.parquet")
            (out/"report.json").write_text(json.dumps({"args":vars(a),"training_feeds":feeds,"history":history},indent=2))
        if i%32==0 or i==len(files):
            pending = out/"progress.tmp"
            torch.save({"config":vars(a),"part":i,"model":model.state_dict(),"optimizer":opt.state_dict(),
                        "scaler":scaler.state_dict(),"rng":rng.bit_generator.state,
                        "cuda_rng":torch.cuda.get_rng_state(),"feeds":feeds,"history":history,"best":best},pending)
            pending.replace(progress)
    model.load_state_dict(torch.load(out/"model.pt",weights_only=True))
    predict(model,"test",vectors("test")).select("feed_id","item_id","pred").write_parquet(out/"test_pred.parquet")


if __name__=="__main__":
    main()
