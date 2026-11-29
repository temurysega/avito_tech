"""Почему v2 хуже v1 на public: покрытие co-vis по сплитам и расхождение моделей на val vs test."""
import sys
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
out = []
p = lambda *a: out.append(" ".join(str(x) for x in a))  # noqa: E731

# 1. покрытие совместных просмотров
for split in ("train", "val", "test"):
    d = pl.read_parquet(ROOT / f"features_covis/{split}/*.parquet", columns=["feed_id", "cv_n", "cv_sum"])
    feeds_any = d.group_by("feed_id").agg((pl.col("cv_n") > 0).any())["cv_n"].mean()
    p(f"covis {split:>5}: candidates with link={(d['cv_n'] > 0).mean():.4f}  feeds with any link={feeds_any:.3f}  mean cv_sum={d['cv_sum'].mean():.5f}")
te_ts = pl.read_parquet(ROOT / "features/test/*.parquet", columns=["feed_id", "timestamp"]).unique("feed_id").sort("timestamp")
pub = te_ts.head(8580)["feed_id"]
d = pl.read_parquet(ROOT / "features_covis/test/*.parquet", columns=["feed_id", "cv_n"])
p(f"covis test public: {(d.filter(pl.col('feed_id').is_in(pub.implode()))['cv_n'] > 0).mean():.4f}  private: {(d.filter(~pl.col('feed_id').is_in(pub.implode()))['cv_n'] > 0).mean():.4f}")

# 2. насколько модели расходятся на val и на test (spearman внутри лент, среднее по лентам)
def within_feed_corr(a, b, split):
    x = pl.read_parquet(ROOT / f"runs/{a}/{split}_pred.parquet").join(pl.read_parquet(ROOT / f"runs/{b}/{split}_pred.parquet"), on=["feed_id", "item_id"], suffix="_b")
    x = x.with_columns(ra=pl.col("pred").rank().over("feed_id"), rb=pl.col("pred_b").rank().over("feed_id"))
    return x.group_by("feed_id").agg(pl.corr("ra", "rb")).drop_nulls()["ra"].mean()

pairs = [("p2_tr64_binary_pos_pa", "p2_tr64_binary_pos_cv_pa"), ("p2_tr64_binary_pos_pa", "nn_h32_pal"),
         ("tr64_all_binary_pos", "p2_tr64_binary_pos_pa"), ("tr64_all_binary_pos", "tr64_all_xendcg")]
for a, b in pairs:
    p(f"within-feed spearman {a} vs {b}: val={within_feed_corr(a, b, 'val'):.4f} test={within_feed_corr(a, b, 'test'):.4f}")
Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")
