"""Проверка сабмита: те же пары, что в sample_submission, без дублей/NaN/inf, нужные типы.

    python -I src/check_submission.py runs/<name>/submission.parquet
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sub = pl.read_parquet(sys.argv[1])
ref = pl.read_parquet(ROOT / "sample_submission.parquet")
assert sub.columns == ["feed_id", "item_id", "score"], sub.columns
sub = sub.with_columns(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), pl.col("score").cast(pl.Float32))
assert len(sub) == len(ref), (len(sub), len(ref))
assert sub.select("feed_id", "item_id").n_unique() == len(sub), "дубликаты"
assert sub["score"].null_count() == 0 and np.isfinite(sub["score"].to_numpy()).all(), "NaN/inf"
j = ref.select("feed_id", "item_id").join(sub, on=["feed_id", "item_id"], how="left", maintain_order="left")
assert j["score"].null_count() == 0, "пары не совпадают с шаблоном"
ties = sub.group_by("feed_id").agg((pl.col("score").n_unique() < pl.len()).alias("t"))["t"].mean()
print(f"OK: rows={len(sub)} feeds={sub['feed_id'].n_unique()} share_feeds_with_ties={ties:.4f}")
sub.write_parquet(sys.argv[1])  # перезаписываем с точными типами int32/int32/float32
