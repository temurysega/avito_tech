"""Выгрузка признаков популярности (nn_cache/*/c_x.npy) с ключами (feed_id, item_id) по part-файлам.

Нужна для проверки признаков на LightGBM: имена файлов совпадают с features/<split>/part-XXXXX.parquet.
train — только части с номером, кратным 8 (те же 64 части, что у локального эталона).

    python -I src/export_cx.py
"""
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
D, C, O = ROOT / "data" / "competition", ROOT / "nn_cache", ROOT / "features_cx"
NAMES = ["cx_hist", "cx_expo", "cx_hist_rate", "cx_expo_rate", "cx_ratio", "cx_expo_clip"]

for split, stride in (("train", 8), ("val", 1), ("test", 1)):
    x = np.load(C / f"{split}_h256" / "c_x.npy", mmap_mode="r")
    off = 0
    (O / split).mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(sorted((D / split / "impressions").glob("*.parquet"))):
        d = pl.read_parquet(f, columns=["feed_id", "item_id"])
        n = int(d["item_id"].list.len().sum())
        if i % stride == 0:
            e = d.explode("item_id")
            part = np.asarray(x[off:off + n]).astype(np.float32)
            num = f.name.split("-")[1]
            e.with_columns([pl.Series(nm, part[:, j]) for j, nm in enumerate(NAMES)]).write_parquet(
                O / split / f"part-{num}.parquet", compression="zstd")
        off += n
    assert off == len(x), (split, off, len(x))
    print(split, "ok", flush=True)
