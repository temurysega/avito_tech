"""Нейросеть на ленту: кандидаты смотрят в историю пользователя (target attention) и друг на друга.

    python -I src/nn_rank.py --name nn_hist_pal --train train_s8 --hist 32 --pal
    python -I src/nn_rank.py --name nn_nohist_pal --train train_s8 --hist 0 --pal

Опыты эксперта: история ± (--hist 0 / 32), поправка на позицию ± (--pal).
PAL: при обучении logit = rel(x) + b(pos), на инференсе только rel(x).
Эпоха выбирается по полному NDCG на val-early; val-late только проверка.
"""
import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from nn_data import load  # noqa: E402
from protocol import report as proto_report, split_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


# ---------------------------------------------------------------- батчи
def make_batch(D, ids, h_use):
    co, ho = D["c_off"], D["h_off"]
    cl = (co[ids + 1] - co[ids]).astype(np.int64)
    hl = np.minimum(ho[ids + 1] - ho[ids], h_use).astype(np.int64) if h_use else np.zeros(len(ids), np.int64)
    B, M = len(ids), int(cl.max())
    rows = np.repeat(np.arange(B), cl)
    cols = np.arange(cl.sum()) - np.repeat(np.cumsum(cl) - cl, cl)
    src = np.repeat(co[ids], cl) + cols

    def padc(a, fill=0, shape=()):
        out = np.full((B, M) + shape, fill, dtype=a.dtype)
        out[rows, cols] = a[src]
        return out

    ce = padc(D["c_emb"], -1)
    cmask = np.zeros((B, M), bool)
    cmask[rows, cols] = True
    b = {
        "c_emb": D["emb"][np.maximum(ce, 0)], "c_ok": ce >= 0, "c_mask": cmask,
        "c_cat": padc(D["c_cat"]), "c_f": padc(D["c_f"], 0, (5,)), "c_y": padc(D["c_y"]), "c_pos": padc(D["c_pos"]),
        "user": D["user"][ids],
    }
    if h_use:
        H = max(int(hl.max()), 1)
        hr = np.repeat(np.arange(B), hl)
        hc = np.arange(hl.sum()) - np.repeat(np.cumsum(hl) - hl, hl)
        hs = np.repeat(ho[ids], hl) + hc

        def padh(a, fill=0):
            out = np.full((B, H), fill, dtype=a.dtype)
            out[hr, hc] = a[hs]
            return out

        he = padh(D["h_emb"], -1)
        hmask = np.zeros((B, H), bool)
        hmask[hr, hc] = True
        b.update({"h_emb": D["emb"][np.maximum(he, 0)], "h_ok": he >= 0, "h_mask": hmask,
                  "h_cat": padh(D["h_cat"]), "h_et": padh(D["h_et"]), "h_es": padh(D["h_es"])})
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items()}


def batches(D, feed_idx, batch_feeds, h_use, shuffle, seed=0):
    """Ленты похожей длины в один батч (меньше паддинга); порядок батчей случайный."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(feed_idx) if shuffle else np.asarray(feed_idx)
    lens = D["c_off"][idx + 1] - D["c_off"][idx]
    chunk = batch_feeds * 64
    out = []
    for s in range(0, len(idx), chunk):
        part = idx[s:s + chunk]
        part = part[np.argsort(lens[s:s + chunk], kind="stable")]
        # бюджет токенов: длинные ленты — меньше лент в батче
        i = 0
        while i < len(part):
            m = int(D["c_off"][part[min(i + batch_feeds, len(part)) - 1] + 1] - D["c_off"][part[min(i + batch_feeds, len(part)) - 1]])
            n = max(8, min(batch_feeds, int(batch_feeds * 96 / max(m, 1))))
            out.append(part[i:i + n])
            i += n
    if shuffle:
        rng.shuffle(out)
    return out


def prefetch(D, batch_list, h_use, depth=6):
    q = queue.Queue(depth)

    def work():
        for ids in batch_list:
            q.put((ids, make_batch(D, ids, h_use)))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


# ---------------------------------------------------------------- модель
class Net(nn.Module):
    def __init__(self, d=128, h_use=32, pal=False, ctx_layers=2, heads=4, drop=0.1, hist_layers=1):
        super().__init__()
        self.h_use, self.pal = h_use, pal
        self.item = nn.Linear(128, d)
        n_sc = 5 + 3 + (4 if h_use else 0)
        self.cand_x = nn.Sequential(nn.Linear(n_sc, d), nn.GELU(), nn.Linear(d, d))
        self.cat = nn.Embedding(64, d)
        self.user = nn.Linear(128, d)
        layer = lambda: nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True, activation="gelu")  # noqa: E731
        if h_use:
            self.et, self.es, self.rec = nn.Embedding(16, d), nn.Embedding(32, d), nn.Embedding(h_use, d)
            self.hist_enc = nn.TransformerEncoder(layer(), hist_layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
            self.cross = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
            self.ln_q, self.ln_f = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.ctx = nn.TransformerEncoder(layer(), ctx_layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if pal:
            self.pos_bias = nn.Embedding(301, 1)
            nn.init.zeros_(self.pos_bias.weight)

    def forward(self, b):
        ce = b["c_emb"].float()
        cn = F.normalize(ce, dim=-1)
        un = F.normalize(b["user"].float(), dim=-1)
        u_cos = torch.einsum("bmd,bd->bm", cn, un)
        sc = [b["c_f"].float(), b["c_ok"].float()[..., None], (ce.norm(dim=-1) / 100)[..., None], u_cos[..., None]]
        if self.h_use:
            hn = F.normalize(b["h_emb"].float(), dim=-1)
            hv = b["h_mask"] & b["h_ok"]
            S = torch.einsum("bmd,bhd->bmh", cn, hn).masked_fill(~hv[:, None, :], -2.0)
            has = hv.any(-1)[:, None].float()
            s_max = S.max(-1).values.clamp(min=-1) * has
            s_max8 = S[:, :, :8].max(-1).values.clamp(min=-1) * has
            s_mean = (S.clamp(min=-1) * hv[:, None, :]).sum(-1) / hv.sum(-1, keepdim=True).clamp(min=1)
            sc += [s_max[..., None], s_max8[..., None], s_mean[..., None], has.expand_as(s_max)[..., None]]
        x = self.item(cn) * b["c_ok"][..., None] + self.cand_x(torch.cat(sc, -1)) + self.cat(b["c_cat"].long().clamp(0, 63))
        u = self.user(un)
        if self.h_use:
            H = b["h_emb"].shape[1]
            xh = (self.item(hn) * b["h_ok"][..., None] + self.cat(b["h_cat"].long().clamp(0, 63)) + self.et(b["h_et"].long().clamp(0, 15))
                  + self.es(b["h_es"].long().clamp(0, 31)) + self.rec(torch.arange(H, device=x.device))[None])
            seq = torch.cat([u[:, None], xh], 1)
            kpm = torch.cat([torch.zeros_like(b["h_mask"][:, :1]), ~b["h_mask"]], 1)  # токен пользователя всегда виден
            seq = self.hist_enc(seq, src_key_padding_mask=kpm)
            att, _ = self.cross(self.ln_q(x), seq, seq, key_padding_mask=kpm, need_weights=False)
            x = x + att
            x = x + self.ff(self.ln_f(x))
        tok = torch.cat([u[:, None], x], 1)
        kpm = torch.cat([torch.zeros_like(b["c_mask"][:, :1]), ~b["c_mask"]], 1)
        tok = self.ctx(tok, src_key_padding_mask=kpm)
        return self.head(tok[:, 1:]).squeeze(-1)


def listwise_loss(logits, y, mask):
    z = logits.float().masked_fill(~mask, float("-inf"))
    logp = F.log_softmax(z, dim=-1).masked_fill(~mask, 0.0)
    yf = y.float()
    npos = yf.sum(-1)
    keep = npos > 0
    return (-(yf * logp).sum(-1)[keep] / npos[keep]).mean()


@torch.no_grad()
def predict(model, D, h_use, dev, batch_feeds=128):
    model.eval()
    n = len(D["feed_id"])
    scores = np.zeros(len(D["c_emb"]), np.float32)
    for ids, b in prefetch(D, batches(D, np.arange(n), batch_feeds, h_use, shuffle=False), h_use):
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            r = model(b).float()
        m = b["c_mask"].cpu().numpy()
        co = D["c_off"]
        cl = co[ids + 1] - co[ids]
        dst = np.repeat(co[ids], cl) + (np.arange(cl.sum()) - np.repeat(np.cumsum(cl) - cl, cl))
        scores[dst] = r.cpu().numpy()[m]
    model.train()
    return scores


def keys(D):
    cl = np.diff(D["c_off"])
    return pl.DataFrame({"feed_id": np.repeat(D["feed_id"], cl), "item_id": D["c_item"], "ts": np.repeat(D["ts"], cl), "target": D["c_y"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", default="train_s8", help="папка nn_cache; 'val_early' — учиться на ранней части val")
    ap.add_argument("--hist", type=int, default=32)
    ap.add_argument("--pal", action="store_true")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--ctx-layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--hist-layers", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--max-feeds", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--init", default=None, help="run, с чекпоинта которого дообучаемся")
    ap.add_argument("--fixed-steps", type=int, default=0, help=">0: учиться ровно столько шагов и сохранить последний (без выбора)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    V = load("val")
    kv = keys(V)
    fv, yv, tv = kv["feed_id"].to_numpy(), kv["target"].to_numpy(), kv["ts"].to_numpy()
    sel_mask = None  # по какой части val выбирать чекпоинт (по умолчанию — early)
    if a.train in ("val_early", "val_early70"):
        T = V
        em = split_masks(V["ts"])["early"]
        q70 = np.quantile(V["ts"][em], 0.7)
        if a.train == "val_early70":  # дообучение на первых 70% early, выбор шага по последним 30% early
            tr_idx = np.flatnonzero(em & (V["ts"] <= q70))
            sel_feeds = em & (V["ts"] > q70)
            sel_mask = np.repeat(sel_feeds, np.diff(V["c_off"]))
        else:
            tr_idx = np.flatnonzero(em)
    else:
        T = load(a.train)
        tr_idx = np.arange(len(T["feed_id"]))
    if a.max_feeds:
        tr_idx = tr_idx[:a.max_feeds]
    use_pal_loss = a.pal and not a.train.startswith("val")  # в val позиции случайны -> поправка не нужна

    model = Net(a.d, a.hist, a.pal, a.ctx_layers, heads=a.heads, drop=a.drop, hist_layers=a.hist_layers).to(dev)
    if a.init:
        model.load_state_dict(torch.load(RUNS / a.init / "model.pt", weights_only=True))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = len(batches(T, tr_idx, a.batch, a.hist, True, 0))
    total = steps_per_epoch * a.epochs
    warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    eval_every = max(1, steps_per_epoch // a.evals_per_epoch)
    hist_log, best = [], (-1, None)
    step, n_bad = 0, 0
    print(f"params={sum(p.numel() for p in model.parameters())} train_feeds={len(tr_idx)} steps/epoch={steps_per_epoch}", flush=True)
    for ep in range(a.epochs):
        if a.fixed_steps and step >= a.fixed_steps:
            break
        run_loss, n_loss = 0.0, 0
        blist = batches(T, tr_idx, a.batch, a.hist, True, a.seed * 100 + ep)
        for bi, (ids, b) in enumerate(prefetch(T, blist, a.hist)):
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                rel = model(b)
            logits = rel.float()
            if use_pal_loss:
                logits = logits + model.pos_bias(b["c_pos"].long().clamp(0, 300)).squeeze(-1)
            loss = listwise_loss(logits, b["c_y"], b["c_mask"])
            if not torch.isfinite(loss):
                n_bad += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()
            n_loss += 1
            step += 1
            if a.fixed_steps and step >= a.fixed_steps:
                pv = predict(model, V, a.hist, dev)
                rep = proto_report(fv, yv, pv, tv)
                rep.update(step=step, minutes=round((time.time() - t0) / 60, 1))
                hist_log.append(rep)
                best = (rep["late"], rep)
                torch.save(model.state_dict(), out / "model.pt")
                kv.select("feed_id", "item_id").with_columns(pred=pl.Series(pv)).write_parquet(out / "val_pred.parquet")
                print(json.dumps(rep), flush=True)
                break
            if (bi + 1) % eval_every == 0 and (len(blist) - bi - 1) >= eval_every // 2 or bi == len(blist) - 1:
                pv = predict(model, V, a.hist, dev)
                rep = proto_report(fv, yv, pv, tv)
                if sel_mask is not None:
                    from metric import ndcg
                    rep["early_tail"] = round(ndcg(fv[sel_mask], yv[sel_mask], pv[sel_mask]), 5)
                sel_key = "early_tail" if sel_mask is not None else "early"
                rep.update(step=step, epoch=round(step / steps_per_epoch, 2), loss=round(run_loss / max(n_loss, 1), 4), bad_steps=n_bad,
                           minutes=round((time.time() - t0) / 60, 1))
                hist_log.append(rep)
                print(json.dumps(rep), flush=True)
                run_loss, n_loss = 0.0, 0
                if a.fixed_steps or rep[sel_key] > best[0]:  # выбор только по early (или хвосту early)
                    best = (rep[sel_key], rep)
                    torch.save(model.state_dict(), out / "model.pt")
                    kv.select("feed_id", "item_id").with_columns(pred=pl.Series(pv)).write_parquet(out / "val_pred.parquet")
    # тест лучшим чекпоинтом
    model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    Te = load("test")
    pt = predict(model, Te, a.hist, dev)
    keys(Te).select("feed_id", "item_id").with_columns(pred=pl.Series(pt)).write_parquet(out / "test_pred.parquet")
    report = {"args": vars(a), "best": best[1], "history": hist_log, "minutes": round((time.time() - t0) / 60, 1),
              "params": sum(p.numel() for p in model.parameters())}
    if a.pal:
        report["pos_bias"] = model.pos_bias.weight.detach().cpu().numpy().ravel()[[0, 1, 2, 5, 10, 20, 50, 100, 200, 290]].round(3).tolist()
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("BEST", json.dumps(best[1]))


if __name__ == "__main__":
    main()
