"""Последние проверки перед планом: (a) идут ли индексы новых объявлений подряд (след порядка показа);
(b) насколько транзуктивный сигнал сильнее для public, чем для private; (c) что выдаёт порядок лент в шаблоне."""
import sys
from pathlib import Path
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
out = []
p = lambda *a: (out.append(" ".join(str(x) for x in a)), Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8"))  # noqa: E731

for split in ("val", "test"):
    cols = ["feed_id", "timestamp", "user_id", "item_id", "item_id__embedding_idx", "history__item_id"] + (["target"] if split == "val" else [])
    d = pl.read_parquet(sorted((DATA / split / "impressions").glob("*.parquet")), columns=cols)
    ex = ["item_id", "item_id__embedding_idx"] + (["target"] if split == "val" else [])
    f = d.select("feed_id", *ex).explode(ex).filter(pl.col("item_id__embedding_idx") >= 0).with_columns(idx_arr=pl.int_range(pl.len()).over("feed_id"))
    s = f.sort("feed_id", "item_id__embedding_idx").with_columns(gap=pl.col("item_id__embedding_idx").diff().over("feed_id"))
    g = s["gap"].drop_nulls()
    p(f"== {split}: соседние (по величине) индексы кандидатов внутри ленты: доля разниц =1: {(g == 1).mean():.4f}, <=10: {(g <= 10).mean():.4f}, медиана разницы={g.median():.0f}")
    if split == "val":
        runs = s.with_columns(run=(pl.col("gap") != 1).fill_null(True).cum_sum().over("feed_id")).with_columns(
            rl=pl.len().over("feed_id", "run"), rr=pl.int_range(pl.len()).over("feed_id", "run"))
        r = runs.filter(pl.col("rl") >= 3)
        p(f"  кандидатов в сериях подряд идущих индексов (длина >=3): {len(r)}; доля позитивов по месту в серии (0,1,2,...): "
          + str(r.group_by(pl.col("rr").clip(0, 5)).agg(pl.col("target").mean().round(4), pl.len()).sort("rr").rows()))

    # (b) транзуктивная «будущая» активность: покрытие у ранних (public) и поздних (private) лент
    t = d.select("feed_id", "timestamp", "user_id").sort("timestamp")
    n_pub = int(round(0.3 * len(t)))
    pub_ids = t.head(n_pub)["feed_id"]
    H = d.select("user_id", pl.col("timestamp").alias("ts_b"), "history__item_id").explode("history__item_id").rename({"history__item_id": "item_id"}).drop_nulls()
    c = d.select("feed_id", "timestamp", "user_id", "item_id").explode("item_id")
    H = H.filter(pl.col("item_id").is_in(c["item_id"].unique().implode()))
    j = c.join(H, on="item_id").filter((pl.col("user_id") != pl.col("user_id_right")) & (pl.col("ts_b") > pl.col("timestamp")))
    a = j.group_by("feed_id", "item_id").agg(pl.len().alias("fut"))
    c = c.join(a, on=["feed_id", "item_id"], how="left").with_columns(pl.col("fut").fill_null(0), pub=pl.col("feed_id").is_in(pub_ids.implode()))
    for lab, m in (("первые 30% лент (как public)", pl.col("pub")), ("остальные 70% (как private)", ~pl.col("pub"))):
        x = c.filter(m)
        p(f"  {split} {lab}: кандидатов с будущей активностью в историях других пользователей ТОГО ЖЕ сплита = {(x['fut'] > 0).mean():.4f}, среднее={x['fut'].mean():.3f}")

# (c) порядок лент в шаблоне
sub = pl.read_parquet(ROOT / "sample_submission.parquet").select("feed_id").unique(maintain_order=True).with_row_index("k")
tt = pl.read_parquet(sorted((DATA / "test" / "impressions").glob("*.parquet")), columns=["feed_id", "timestamp"])
x = sub.join(tt, on="feed_id")
p(f"== шаблон: spearman(порядок ленты в шаблоне, timestamp)={x.select(pl.corr('k', 'timestamp', method='spearman')).item():+.4f}; "
  f"spearman(порядок, feed_id)={x.select(pl.corr('k', 'feed_id', method='spearman')).item():+.4f}")
fo = tt.with_row_index("file_k")
x2 = sub.join(fo, on="feed_id")
p(f"  порядок лент в шаблоне совпадает с порядком в parquet-файлах test: {bool((x2['k'] == x2['file_k']).all())}")
