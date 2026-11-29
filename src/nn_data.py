"""Упаковка лент в плоские numpy-массивы для нейросети.

    python -I src/nn_data.py --split val
    python -I src/nn_data.py --split test
    python -I src/nn_data.py --split train --stride 8      # те же 64 части, что у LightGBM

Результат nn_cache/<split>[_s<stride>]/*.npy:
  ленты:     feed_id, ts, user (F,128 int8), c_off (F+1), h_off (F+1)
  кандидаты: c_emb (индекс в компактной таблице или -1), c_cat, c_f (N,5 float16), c_y, c_pos, c_item
  история:   h_emb, h_cat, h_et, h_es   (последние H_MAX событий, от новых к старым)
  emb:       компактная таблица int8 (U,128) — только нужные строки
"""
import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features import DATA, open_emb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "nn_cache"
H_MAX = 64


def pack(split, stride=1, hmax=H_MAX):
    files = sorted((DATA / split / "impressions").glob("*.parquet"))[::stride]
    acc = {k: [] for k in ["feed_id", "ts", "user", "c_len", "h_len", "c_emb", "c_cat", "c_f", "c_y", "c_pos", "c_item",
                           "h_emb", "h_cat", "h_et", "h_es"]}
    t0 = time.time()
    for i, f in enumerate(files):
        sch = pl.read_parquet_schema(f)
        cols = ["feed_id", "timestamp", "category_id", "f1", "f2", "f3", "f4", "f5", "item_id", "item_id__embedding_idx",
                "user_embedding", "history__item_id__embedding_idx", "history__category_id", "history__event_type",
                "history__event_source"] + [c for c in ("target", "pos") if c in sch]
        d = pl.read_parquet(f, columns=cols).with_columns(
            [pl.col(c).list.head(hmax) for c in ["history__item_id__embedding_idx", "history__category_id",
                                                   "history__event_type", "history__event_source"]])
        acc["feed_id"].append(d["feed_id"].to_numpy())
        acc["ts"].append(d["timestamp"].to_numpy())
        acc["user"].append(np.asarray(d["user_embedding"].to_list(), dtype=np.int8))
        acc["c_len"].append(d["item_id"].list.len().to_numpy())
        acc["h_len"].append(d["history__item_id__embedding_idx"].list.len().to_numpy())
        ex = lambda c, dt: d[c].explode().drop_nulls().to_numpy().astype(dt)  # noqa: E731
        acc["c_emb"].append(ex("item_id__embedding_idx", np.int64))
        acc["c_cat"].append(ex("category_id", np.int8))
        acc["c_f"].append(np.stack([ex(c, np.float16) for c in ["f1", "f2", "f3", "f4", "f5"]], 1))
        n = len(acc["c_emb"][-1])
        acc["c_y"].append(ex("target", np.int8) if "target" in d.columns else np.zeros(n, np.int8))
        acc["c_pos"].append(ex("pos", np.int16) if "pos" in d.columns else np.zeros(n, np.int16))
        acc["c_item"].append(ex("item_id", np.int32))
        acc["h_emb"].append(ex("history__item_id__embedding_idx", np.int64))
        acc["h_cat"].append(ex("history__category_id", np.int8))
        acc["h_et"].append(ex("history__event_type", np.int8))
        acc["h_es"].append(ex("history__event_source", np.int8))
        if (i + 1) % 8 == 0 or i + 1 == len(files):
            print(f"[{split}] read {i + 1}/{len(files)} t={time.time() - t0:.0f}s", flush=True)
    a = {k: np.concatenate(v) for k, v in acc.items()}
    # компактная таблица эмбеддингов
    emb = open_emb(split)
    allidx = np.concatenate([a["c_emb"], a["h_emb"]])
    uniq = np.unique(allidx[allidx >= 0])
    table = np.empty((len(uniq), 128), np.int8)
    step = 2_000_000
    for s in range(0, len(uniq), step):  # индексы отсортированы -> почти последовательное чтение
        table[s:s + step] = emb[uniq[s:s + step]]
    remap = lambda x: np.where(x >= 0, np.searchsorted(uniq, np.maximum(x, 0)), -1).astype(np.int32)  # noqa: E731
    a["c_emb"], a["h_emb"] = remap(a["c_emb"]), remap(a["h_emb"])
    a["c_off"] = np.r_[0, np.cumsum(a.pop("c_len"))].astype(np.int64)
    a["h_off"] = np.r_[0, np.cumsum(a.pop("h_len"))].astype(np.int64)
    a["emb"] = table
    out = CACHE / ((split if stride == 1 else f"{split}_s{stride}") + ("" if hmax == H_MAX else f"_h{hmax}"))
    out.mkdir(parents=True, exist_ok=True)
    for k, v in a.items():
        np.save(out / f"{k}.npy", v)
    print(f"[{split}] feeds={len(a['feed_id'])} cands={len(a['c_emb'])} hist={len(a['h_emb'])} emb_rows={len(table)} "
          f"t={time.time() - t0:.0f}s -> {out}", flush=True)


def load(name, mmap=False, cx_file=None, extra=None, cx_cols=None):
    """mmap=True: массивы не копируются в RAM процесса (несколько процессов на одной машине делят page cache).
    cx_file: подменить признаки популярности c_x вариантом из nn_cache/<name>/alt/<cx_file>.npy."""
    d = CACHE / name
    D = {p.stem: np.load(p, mmap_mode="r" if mmap else None) for p in d.glob("*.npy")}
    return with_cx(D, name, cx_file, mmap, extra, cx_cols)


def with_cx(D, name, cx_file, mmap=False, extra=None, cx_cols=None):
    """cx_file — другой вариант популярности вместо c_x; extra — доп. признаки кандидатов из alt/<имя>.npy, дописываются к c_x."""
    if cx_file or extra or cx_cols:
        D = dict(D)
    if cx_file:
        D["c_x"] = np.load(CACHE / name / "alt" / f"{cx_file}.npy", mmap_mode="r" if mmap else None)
    if cx_cols:  # ослабленная популярность: только выбранные столбцы c_x (например 5 — ограниченный счётчик показов)
        D["c_x"] = np.ascontiguousarray(np.asarray(D["c_x"])[:, list(cx_cols)])
    if extra:
        D["c_x"] = np.concatenate([np.asarray(D["c_x"])] + [np.load(CACHE / name / "alt" / f"{e}.npy") for e in extra], 1)
    return D


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--hmax", type=int, default=H_MAX, help="сколько последних событий истории хранить")
    a = ap.parse_args()
    pack(a.split, a.stride, a.hmax)
