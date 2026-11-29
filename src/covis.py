"""Совместные просмотры (co-visitation) объявлений по историям пользователей.

    python -I src/covis.py build      # матрица по историям train-частей, НЕ входящих в 64 обучающие (без утечки меток)
    python -I src/covis.py feats      # признаки для features/{train(64),val,test} -> features_covis/<split>/part-*.parquet

Пара (a, b): объявления на расстоянии <= W в истории одного пользователя, вес 1/расстояние.
Храним только пары, где b — кандидат в train64/val/test. Сила связи нормируется на популярность b: w / pop(b)^0.5.
Признаки кандидата c по последним K событиям истории: сумма/максимум связи с затуханием по свежести, число связанных событий.
"""
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
OUT = ROOT / "covis"
W, H_BUILD, K_FEAT = 3, 64, 32


def target_items():
    return np.unique(np.concatenate([np.load(ROOT / f"nn_cache/{s}/c_item.npy") for s in ("train_s8", "val", "test")])).astype(np.int64)


def pairs_from_lists(items_list, T):
    """items_list: polars Series list[int32] (новые -> старые). Возвращает key=a<<32|b, w."""
    lens = items_list.list.len().to_numpy().astype(np.int64)
    x = items_list.explode().drop_nulls().to_numpy().astype(np.int64)
    row = np.repeat(np.arange(len(lens)), lens)
    keys, ws = [], []
    for k in range(1, W + 1):
        same = row[k:] == row[:-k]
        a, b = x[:-k][same], x[k:][same]
        for u, v in ((a, b), (b, a)):
            pos = np.searchsorted(T, v)
            ok = (pos < len(T)) & (T[np.minimum(pos, len(T) - 1)] == v) & (u != v) & (u > 0)
            keys.append((u[ok] << 32) | v[ok])
            ws.append(np.full(ok.sum(), 1.0 / k, np.float32))
    return np.concatenate(keys), np.concatenate(ws)


def build():
    OUT.mkdir(exist_ok=True)
    T = target_items()
    files = [f for i, f in enumerate(sorted((DATA / "train" / "impressions").glob("*.parquet"))) if i % 8 != 0]
    t0 = time.time()
    agg = None
    for s in range(0, len(files), 16):
        d = pl.read_parquet(files[s:s + 16], columns=["history__item_id"]).select(pl.col("history__item_id").list.head(H_BUILD))
        k, w = pairs_from_lists(d["history__item_id"], T)
        part = pl.DataFrame({"key": k, "w": w}).group_by("key").agg(pl.col("w").sum())
        agg = part if agg is None else pl.concat([agg, part]).group_by("key").agg(pl.col("w").sum())
        print(f"build {min(s + 16, len(files))}/{len(files)} pairs_in_chunk={len(k)} uniq_total={len(agg)} t={time.time() - t0:.0f}s", flush=True)
    agg = agg.with_columns(b=(pl.col("key") & 0xFFFFFFFF))
    pop = agg.group_by("b").agg(pop=pl.col("w").sum())
    agg = agg.join(pop, on="b").with_columns(s=(pl.col("w") / pl.col("pop").sqrt()).cast(pl.Float32)).select("key", "s", "w").sort("key")
    agg.write_parquet(OUT / "covis.parquet")
    print("saved", len(agg), f"t={time.time() - t0:.0f}s")


def feats():
    cv = pl.read_parquet(OUT / "covis.parquet")
    keys, sval, wval = cv["key"].to_numpy(), cv["s"].to_numpy(), cv["w"].to_numpy()
    decay = np.exp(-np.arange(K_FEAT) / 8.0).astype(np.float32)
    for split, files in (("val", sorted((DATA / "val" / "impressions").glob("*.parquet"))),
                         ("test", sorted((DATA / "test" / "impressions").glob("*.parquet"))),
                         ("train", sorted((DATA / "train" / "impressions").glob("*.parquet"))[::8])):
        od = ROOT / "features_covis" / split
        od.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for f in files:
            d = pl.read_parquet(f, columns=["feed_id", "item_id", "history__item_id"]).with_columns(pl.col("history__item_id").list.head(K_FEAT))
            ml = d["item_id"].list.len().to_numpy().astype(np.int64)
            hl = d["history__item_id"].list.len().to_numpy().astype(np.int64)
            c = d["item_id"].explode().to_numpy().astype(np.int64)
            h = d["history__item_id"].explode().drop_nulls().to_numpy().astype(np.int64) if hl.sum() else np.zeros(0, np.int64)
            hoff = np.r_[0, np.cumsum(hl)]
            # матрица (кандидат x событие истории) для каждой ленты — разворачиваем в плоские пары
            feed_of_c = np.repeat(np.arange(len(ml)), ml)
            nh = hl[feed_of_c]
            ci = np.repeat(np.arange(len(c)), nh)
            j = np.arange(nh.sum()) - np.repeat(np.cumsum(nh) - nh, nh)
            hv = h[hoff[feed_of_c][ci] + j] if len(ci) else np.zeros(0, np.int64)
            q = (hv << 32) | c[ci]
            pos = np.searchsorted(keys, q)
            pos = np.minimum(pos, len(keys) - 1)
            hit = keys[pos] == q
            sv = np.where(hit, sval[pos], 0).astype(np.float32)
            wv = np.where(hit, wval[pos], 0).astype(np.float32)
            dec = decay[j]
            n = len(c)
            res = {
                "cv_sum": np.bincount(ci, sv * dec, n), "cv_max": np.zeros(n, np.float32), "cv_raw_sum": np.bincount(ci, wv * dec, n),
                "cv_n": np.bincount(ci, hit.astype(np.float32), n), "cv_sum8": np.bincount(ci, sv * (j < 8), n),
            }
            np.maximum.at(res["cv_max"], ci, sv)
            out = pl.DataFrame({"feed_id": np.repeat(d["feed_id"].to_numpy(), ml), "item_id": c.astype(np.int32),
                                **{k: v.astype(np.float32) for k, v in res.items()}})
            out = out.with_columns(cv_sum_rk=(pl.col("cv_sum").rank("average").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32))
            out.write_parquet(od / f"part-{f.name.split('-')[1]}.parquet")
        print(f"feats {split}: {len(files)} parts t={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    {"build": build, "feats": feats}[sys.argv[1]]()
