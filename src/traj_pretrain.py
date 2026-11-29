"""Предобучение энкодера траектории: по истории пользователя предсказать следующее НОВОЕ объявление
(которого ещё не было в этой истории), и скор этого энкодера для каждого кандидата как признак ранкера.

Данные — только истории train (вход, без кликов лент). Последовательность на пользователя одна — снимок с самой длинной
историей (более ранние снимки почти целиком в нём). Перекрёстное обучение по пользователям: энкодер A учится на половине 0,
B — на половине 1; признак для лент train берётся от энкодера чужой половины (иначе энкодер мог видеть продолжение именно этой
истории — утечка в признак), для val/test — среднее A и B.

Модель: башня объявления (MLP по контентному эмбеддингу 128) + каузальный трансформер по событиям истории
(объявление, категория, тип и источник события, давность). Лосс — InfoNCE: запрос в позиции t против объявления t+1,
если оно новое; негативы — цели остальных пар батча (дубликаты объявления маскируются).

Выход: nn_cache/<split>_h256/alt/c_traj.npy (кандидатов, 2) float16: косинус запроса после последнего события
с кандидатом и он же минус среднее по ленте.

    python -I src/traj_pretrain.py --name traj_v1 --epochs 3
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from nn_data import CACHE, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
RUNS = ROOT / "runs"
L = 256


class TrajEncoder(nn.Module):
    def __init__(self, d=128, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(128, d), nn.GELU(), nn.Linear(d, d))
        self.cat, self.et, self.es, self.rec = nn.Embedding(64, d), nn.Embedding(16, d), nn.Embedding(32, d), nn.Embedding(L, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def item_vec(self, ev):
        return F.normalize(self.k(self.item(ev)), dim=-1)

    def forward(self, ev, cat, et, es, ln):
        """ev (B,T,128) хронологически, выравнивание влево (0 — самое старое), ln (B,) длины; выход — запросы (B,T,d)."""
        B, T, _ = ev.shape
        ar = torch.arange(T, device=ev.device)
        valid = ar[None] < ln[:, None]
        rec = (ln[:, None] - 1 - ar[None]).clamp(0, L - 1)  # давность: 0 — самое свежее событие
        x = self.item(ev) + self.cat(cat) + self.et(et) + self.es(es) + self.rec(rec)
        x = x * valid[..., None]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=ev.device), 1)
        h = self.enc(x, mask=causal)  # паддинг справа: реальные позиции видят только реальные события слева
        return F.normalize(self.q(h), dim=-1)


class Hist:
    """Истории сплита в RAM (таблица эмбеддингов train ~10 ГБ — на занятую карту не помещается); на GPU уходят только батчи.
    Последние до L событий каждой ленты, хронологически, выравнивание влево."""

    def __init__(self, D, dev):
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
        self.dev = dev
        self.emb = t(D["emb"])
        self.h_emb = t(D["h_emb"].astype(np.int32, copy=False))
        self.h_cat, self.h_et, self.h_es = t(D["h_cat"]), t(D["h_et"]), t(D["h_es"])
        self.h_off = t(D["h_off"].astype(np.int64, copy=False))
        self.c_off_np = np.asarray(D["c_off"])
        self.c_emb = D["c_emb"]

    def batch(self, ids):
        ids = torch.as_tensor(np.asarray(ids), dtype=torch.int64)
        h0 = self.h_off[ids]
        ln = (self.h_off[ids + 1] - h0).clamp(max=L)
        T = max(int(ln.max()), 1)
        ar = torch.arange(T)
        valid = ar[None] < ln[:, None]
        # в кэше события от новых к старым: позиция j (хронологическая) = событие (ln-1-j) от новых
        src = torch.where(valid, h0[:, None] + (ln[:, None] - 1 - ar[None]), torch.zeros_like(h0[:, None]))
        it = torch.where(valid, self.h_emb[src], torch.full_like(src, -1, dtype=torch.int32))
        g = lambda x: x.to(self.dev, non_blocking=True)  # noqa: E731
        ev = g(self.emb[it.clamp(min=0).long()]).float()
        it = g(it)
        ev = F.normalize(ev, dim=-1) * (it >= 0)[..., None]
        return (ev, g(self.h_cat[src].long().clamp(0, 63)), g(self.h_et[src].long().clamp(0, 15)), g(self.h_es[src].long().clamp(0, 31)),
                g(ln), it)


def train_fold(H, seqs, a, dev, log):
    model = TrajEncoder(a.d, a.layers, a.heads).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(seqs) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(a.seed)
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        order = rng.permutation(seqs)
        run = []
        for s in range(0, len(order), a.batch):
            ids = order[s:s + a.batch]
            ev, cat, et, es, ln, it = H.batch(ids)
            B, T = it.shape
            # «новое» событие: объявления не было раньше в этой истории
            same = (it[:, :, None] == it[:, None, :]) & torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev), -1)[None]
            new = (it >= 0) & ~same.any(-1)
            # пары (запрос в t, объявление t+1), t+1 новое; не больше P пар на последовательность
            tgt_new = torch.zeros_like(new)
            tgt_new[:, :-1] = new[:, 1:]
            pick = tgt_new & (torch.rand(B, T, device=dev) < (a.pairs / tgt_new.sum(-1, keepdim=True).clamp(min=1)))
            bi, ti = pick.nonzero(as_tuple=True)
            if len(bi) < 2:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = model(ev, cat, et, es, ln)[bi, ti]
                k = model.item_vec(ev[bi, ti + 1])
            q, k = q.float(), k.float()
            tid = it[bi, ti + 1]
            logits = (q @ k.T) * model.logit_scale.exp().clamp(max=100)
            dup = (tid[:, None] == tid[None, :]) & ~torch.eye(len(tid), dtype=torch.bool, device=dev)
            loss = F.cross_entropy(logits.masked_fill(dup, -1e4), torch.arange(len(tid), device=dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run.append(float(loss))
            if step % 500 == 0:
                log(f"  шаг {step}/{steps} эпоха {ep} loss={np.mean(run[-500:]):.4f} пар/батч={len(tid)} {time.time() - t0:.0f}s")
    return model


@torch.no_grad()
def scores(model, H, feeds, dev, batch=512):
    """Косинус запроса после последнего события истории с каждым кандидатом ленты (по порядку кандидатов кэша)."""
    model.eval()
    out = np.zeros(int(H.c_off_np[-1]), np.float32)
    c_emb = H.c_emb
    for s in range(0, len(feeds), batch):
        ids = feeds[s:s + batch]
        ev, cat, et, es, ln, it = H.batch(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = model(ev, cat, et, es, ln)
        last = q[torch.arange(len(ids), device=dev), (ln - 1).clamp(min=0)].float() * (ln > 0)[:, None]
        c0, c1 = H.c_off_np[ids], H.c_off_np[ids + 1]
        cl = c1 - c0
        cidx = np.concatenate([np.arange(x, y) for x, y in zip(c0, c1)])
        ce = torch.from_numpy(c_emb[cidx].astype(np.int64))
        cv = F.normalize(H.emb[ce.clamp(min=0)].to(dev).float(), dim=-1) * (ce >= 0).to(dev)[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kv = model.item_vec(cv)
        rep = torch.from_numpy(np.repeat(np.arange(len(ids)), cl)).to(dev)
        out[cidx] = (last[rep] * kv.float()).sum(-1).cpu().numpy()
    model.train()
    return out


def user_ids(split, feed_order, stride=1):
    u = pl.read_parquet(sorted((DATA / split / "impressions").glob("*.parquet"))[::stride], columns=["feed_id", "user_id"])
    assert np.array_equal(u["feed_id"].to_numpy(), feed_order), f"{split}: порядок лент не совпал с кэшем"
    uid = u["user_id"].to_numpy().astype(np.int64)
    return np.where(uid > 0, uid, -u["feed_id"].to_numpy().astype(np.int64))  # анонимные — каждая лента отдельно


def export(split, parts, dev, log, D=None):
    """split — папка кэша (train_h256, val_h256, ...); parts: список (маска лент, [модели]) — для этих лент скор = среднее косинусов моделей."""
    D = load(split) if D is None else D
    H = Hist(D, dev)
    acc = np.zeros(int(H.c_off_np[-1]), np.float32)
    for mask, models in parts:
        feeds = np.flatnonzero(mask)
        cm = np.repeat(mask, np.diff(H.c_off_np))
        s = np.mean([scores(m, H, feeds, dev) for m in models], 0)
        acc[cm] = s[cm]
    sizes = np.diff(H.c_off_np)
    fid = np.repeat(np.arange(len(sizes)), sizes)
    mean = np.bincount(fid, acc, len(sizes)) / np.maximum(sizes, 1)
    X = np.stack([acc, acc - mean[fid]], 1).astype(np.float16)
    dst = CACHE / split / "alt"
    dst.mkdir(exist_ok=True)
    np.save(dst / "c_traj.npy", X)
    log(f"{split}: сохранён {dst / 'c_traj.npy'} {X.shape}; косинус: mean={acc.mean():.3f} sd={acc.std():.3f}")
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="traj_v1")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--pairs", type=int, default=32, help="пар «запрос — следующее новое» на последовательность в батче")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", default="train_h256")
    ap.add_argument("--stride", type=int, default=1, help="шаг частей train при чтении user_id (как при упаковке кэша)")
    ap.add_argument("--export-only", action="store_true", help="не учить: взять runs/<name>/enc_A.pt и enc_B.pt и только посчитать c_traj")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    from runlog import snapshot
    snapshot(out, a)
    lines = []

    def log(*x):
        s = " ".join(str(v) for v in x)
        lines.append(s)
        print(s, flush=True)
        (out / "train.log").write_text("\n".join(lines), encoding="utf-8")

    dev = torch.device("cuda")
    t0 = time.time()
    D = load(a.train)
    H = Hist(D, dev)
    uid = user_ids("train", np.asarray(D["feed_id"]), a.stride)
    hl = np.diff(np.asarray(D["h_off"]))
    # одна последовательность на пользователя — лента с самой длинной историей
    df = pl.DataFrame({"i": np.arange(len(uid)), "u": uid, "hl": hl}).filter(pl.col("hl") >= 3)
    best = df.sort("hl", descending=True).unique("u", keep="first", maintain_order=False)
    seqs = best["i"].to_numpy()
    fold_u = (best["u"].to_numpy() * 2654435761 % 2 ** 32) % 2
    if a.max_seqs:
        keep = np.random.default_rng(0).permutation(len(seqs))[: a.max_seqs]
        seqs, fold_u = seqs[keep], fold_u[keep]
    log(f"train: лент {len(uid)}, пользователей с историей ≥3: {len(seqs)}; половины {np.bincount(fold_u).tolist()} ({time.time() - t0:.0f}s)")
    models = []
    for f in (0, 1):
        if a.export_only:
            m = TrajEncoder(a.d, a.layers, a.heads).to(dev)
            m.load_state_dict(torch.load(out / f"enc_{'AB'[f]}.pt", weights_only=True, map_location=dev))
            models.append(m)
            continue
        log(f"энкодер {'AB'[f]}: учится на половине {f}")
        m = train_fold(H, seqs[fold_u == f], a, dev, log)
        torch.save(m.state_dict(), out / f"enc_{'AB'[f]}.pt")
        models.append(m)
    del H
    torch.cuda.empty_cache()
    # train: признак от энкодера чужой половины
    fold_feed = (uid * 2654435761 % 2 ** 32) % 2
    export(a.train, [(fold_feed == 0, [models[1]]), (fold_feed == 1, [models[0]])], dev, log, D)
    del D
    for split in ("val_h256", "test_h256"):
        Ds = load(split)
        export(split, [(np.ones(len(Ds["feed_id"]), bool), models)], dev, log, Ds)
    log(f"готово за {(time.time() - t0) / 60:.1f} мин")
    (out / "report.json").write_text(json.dumps({"args": vars(a), "minutes": round((time.time() - t0) / 60, 1)}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
