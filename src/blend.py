"""Бленд run-ов по z-score внутри ленты (без ничьих). python -I src/blend.py run1 run2 ..."""
import sys
from pathlib import Path
import polars as pl
sys.path.insert(0, str(Path(__file__).parent))
from metric import all_ndcg
ROOT = Path(__file__).resolve().parents[1]
runs = sys.argv[1:]
v = pl.read_parquet(ROOT / "features/val/*.parquet", columns=["feed_id", "item_id", "target"])
for r in runs:
    v = v.join(pl.read_parquet(ROOT / f"runs/{r}/val_pred.parquet").rename({"pred": r}), on=["feed_id", "item_id"])
z = lambda c: (pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)
v = v.with_columns([z(r).alias("z_" + r) for r in runs])
f, y = v["feed_id"].to_numpy(), v["target"].to_numpy()
for r in runs:
    print(r, {k: round(x, 4) for k, x in all_ndcg(f, y, v[r].to_numpy()).items()})
print("BLEND", {k: round(x, 4) for k, x in all_ndcg(f, y, v.select(pl.sum_horizontal(["z_" + r for r in runs])).to_series().to_numpy()).items()})
