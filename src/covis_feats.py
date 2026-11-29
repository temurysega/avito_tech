"""Co-visitation без утечки и с одинаковым смыслом в train / val / test.

Пул «чужих» снимков: для каждой пары (пользователь, день) — последний снимок истории (20 самых свежих разных объявлений).
Пользователи train прорежены до плотности test (как в pop_feats, доля 0.027). Пользователи делятся на две половины по хешу:
признаки ленты пользователя из половины A считаются только по снимкам половины B и наоборот — свой пользователь
никогда не попадает в пул, а плотность пула одинакова в train и test. Окно — строго более ранние дни [d-W, d-1].

Для кандидата c ленты с недавней историей h_0..h_{K-1} (от новых к старым), C(a, b) — в скольких снимках окна
встречались вместе a и b, P(x) — в скольких снимках окна есть x, S — число снимков в окне:
  0: log1p(Σ_k 0.8^k · C(h_k, c))               взвешенная по свежести сумма совместных встреч
  1: log1p(max_k C(h_k, c))                      максимум по одному объявлению истории
  2: Σ_k C(h_k, c) / sqrt(P(h_k) · P(c) + 1)     сумма с поправкой на популярность обоих
  3: log1p(1e3 · Σ_k 0.8^k · C(h_k, c) / S)      то же, что 0, в долях от размера окна

Выход: nn_cache/<split>_h256/alt/c_covis.npy (кандидатов, 4) float16 в порядке кандидатов кэша.

    python -I src/covis_feats.py --coverage-only      # сначала покрытие на val/test
    python -I src/covis_feats.py --workers 48
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
CACHE = ROOT / "nn_cache"
SPLITS = ("train", "val", "test")
KP, KQ = 20, 10  # объявлений истории: в снимке пула / в запросе
G = {}  # таблицы окон (общие для потоков; fork с polars опасен — используем потоки)


def day_of(ts):
    return ((ts.cast(pl.Int64) + 3 * 3600) // 86400).cast(pl.Int32)


def ukey():
    return pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64)).otherwise(-pl.col("feed_id").cast(pl.Int64))


def half_of(u):
    return ((u * 2654435761) % (2 ** 32) >> 7) % 2


def build_pool(train_rate):
    snaps = []
    for s in SPLITS:
        lf = pl.scan_parquet(sorted((DATA / s / "impressions").glob("*.parquet"))).select(
            "feed_id", "user_id", "timestamp", pl.col("history__item_id").list.head(60).alias("h"))
        d = lf.with_columns(u=ukey(), d=day_of(pl.col("timestamp"))).drop("user_id").collect()
        if s == "train" and train_rate < 1:
            d = d.filter((pl.col("u").hash(42) % 100000) < int(train_rate * 100000))
        d = d.sort("timestamp").unique(["u", "d"], keep="last")
        snaps.append(d.select("u", "d", pl.col("h").list.unique(maintain_order=True).list.head(KP)))
    P = pl.concat(snaps)
    P = P.with_columns(half=pl.Series(half_of(P["u"].to_numpy())))
    return P


def pairs_of(P):
    """Все упорядоченные пары разных объявлений внутри снимка: (a, b, день, половина)."""
    e = P.with_row_index("sid").explode("h").drop_nulls("h")
    j = e.join(e.select("sid", pl.col("h").alias("h2")), on="sid").filter(pl.col("h") != pl.col("h2"))
    return j.select("h", "h2", "d", "half"), e.select("h", "d", "half")


def window_tables(pr, it, n_snap, W, days):
    """Для каждого (половина, день-цель): отсортированные ключи пар и счётчики, счётчики объявлений, число снимков."""
    T = {}
    a, b = pr["h"].to_numpy().astype(np.int64), pr["h2"].to_numpy().astype(np.int64)
    pk = (a << 32) | b
    pd_, ph = pr["d"].to_numpy(), pr["half"].to_numpy()
    ia, idd, ih = it["h"].to_numpy().astype(np.int64), it["d"].to_numpy(), it["half"].to_numpy()
    for h in (0, 1):
        for d in days:
            m = (ph == h) & (pd_ >= d - W) & (pd_ < d)
            k, c = np.unique(pk[m], return_counts=True)
            mi = (ih == h) & (idd >= d - W) & (idd < d)
            ki, ci = np.unique(ia[mi], return_counts=True)
            S = sum(n_snap.get((h, dd), 0) for dd in range(d - W, d))
            T[(h, d)] = (k, c.astype(np.float32), ki, ci.astype(np.float32), float(S))
    return T


def lookup(keys, vals, q):
    i = np.searchsorted(keys, q)
    i = np.minimum(i, len(keys) - 1)
    return np.where(keys[i] == q, vals[i], 0.0) if len(keys) else np.zeros(len(q), np.float32)


def feats_for(cand, hist, table):
    """cand (N,) объявления; hist (N, KQ) недавняя история ленты кандидата (-1 — нет)."""
    k, c, ki, ci, S = table
    N = len(cand)
    q = (hist.astype(np.int64) << 32) | cand.astype(np.int64)[:, None]
    C = lookup(k, c, q.reshape(-1)).reshape(N, KQ) * (hist >= 0)
    Ph = lookup(ki, ci, hist.reshape(-1).astype(np.int64)).reshape(N, KQ)
    Pc = lookup(ki, ci, cand.astype(np.int64))
    w = 0.8 ** np.arange(KQ, dtype=np.float32)
    ws = (C * w).sum(1)
    return np.stack([np.log1p(ws), np.log1p(C.max(1)), (C / np.sqrt(Ph * Pc[:, None] + 1)).sum(1),
                     np.log1p(1e3 * ws / max(S, 1.0))], 1).astype(np.float32)


def part_feats(path):
    d = pl.read_parquet(path, columns=["feed_id", "user_id", "timestamp", "item_id", "history__item_id"]).with_columns(
        u=ukey(), d=day_of(pl.col("timestamp")), hq=pl.col("history__item_id").list.unique(maintain_order=True).list.head(KQ))
    n = d["item_id"].list.len().to_numpy()
    cand = d["item_id"].explode().to_numpy()
    hq = np.full((len(d), KQ), -1, np.int64)
    lens = d["hq"].list.len().to_numpy()
    flat = d["hq"].explode().drop_nulls().to_numpy()
    hq[np.arange(KQ)[None] < lens[:, None]] = flat
    fd, fh = d["d"].to_numpy(), half_of(d["u"].to_numpy())
    out = np.zeros((len(cand), 4), np.float32)
    rep = np.repeat(np.arange(len(d)), n)
    for (dd, h) in set(zip(fd.tolist(), fh.tolist())):
        fm = (fd == dd) & (fh == h)
        cm = fm[rep]
        tab = G["T"].get((1 - h, dd))  # снимки ДРУГОЙ половины пользователей
        if tab is None:
            continue
        out[cm] = feats_for(cand[cm], hq[rep[cm]], tab)
    return cand, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=7)
    ap.add_argument("--train-rate", type=float, default=0.027)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--coverage-only", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    P = build_pool(a.train_rate)
    n_snap = {(int(h), int(d)): int(c) for h, d, c in P.group_by("half", "d").len().iter_rows()}
    pr, it = pairs_of(P)
    print(f"пул: снимков {P.height}, пар {pr.height:,}, дней {P['d'].n_unique()} ({time.time() - t0:.0f}s)", flush=True)
    days = sorted(set(P["d"].unique().to_list()) | set(range(int(P["d"].min()), int(P["d"].max()) + 2)))
    G["T"] = window_tables(pr, it, n_snap, a.window, days)
    del pr, it
    print(f"таблицы окон готовы ({time.time() - t0:.0f}s)", flush=True)
    splits = ("val", "test") if a.coverage_only else ("val", "test", "train")
    for s in splits:
        files = sorted((DATA / s / "impressions").glob("*.parquet"))
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(part_feats, files))
        items = np.concatenate([r[0] for r in res])
        X = np.concatenate([r[1] for r in res])
        ref = np.load(CACHE / f"{s}_h256" / "c_item.npy", mmap_mode="r")
        assert len(items) == len(ref) and np.array_equal(items, ref), f"{s}: порядок кандидатов не совпал с кэшем"
        off = np.load(CACHE / f"{s}_h256" / "c_off.npy")
        ts = np.load(CACHE / f"{s}_h256" / "ts.npy")
        day = (ts.astype(np.int64) + 3 * 3600) // 86400
        fid = np.repeat(np.arange(len(off) - 1), np.diff(off))
        pos = X[:, 0] > 0
        nz_feed = np.bincount(fid, pos, len(off) - 1)
        # лента «различает хотя бы двух кандидатов»: признак 0 не постоянен внутри ленты
        mx = np.full(len(off) - 1, -np.inf)
        mn = np.full(len(off) - 1, np.inf)
        np.maximum.at(mx, fid, X[:, 0])
        np.minimum.at(mn, fid, X[:, 0])
        diff = mx > mn
        for dd in np.unique(day):
            fm = day == dd
            if fm.sum() < 50:
                continue
            print(f"  {s} {np.datetime64(int(dd), 'D')}: лент {int(fm.sum())}, кандидатов с co-vis>0 {float(pos[np.repeat(fm, np.diff(off))].mean()):.3f}, "
                  f"лент, где признак различает кандидатов {float(diff[fm].mean()):.3f}, лент хоть с одним >0 {float((nz_feed[fm] > 0).mean()):.3f}", flush=True)
        if not a.coverage_only:
            dst = CACHE / f"{s}_h256" / "alt"
            dst.mkdir(exist_ok=True)
            np.save(dst / "c_covis.npy", X.astype(np.float16))
            print(f"{s}: сохранён {dst / 'c_covis.npy'} {X.shape} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
