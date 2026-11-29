"""Утечка через несколько лент одного пользователя: насколько она поднимает NDCG на val.

Для ленты A пользователя u смотрим все его ленты B позже A:
  in_later_hist  — кандидат A есть в истории какой-то B (пользователь с ним взаимодействовал после A);
  in_later_cands — кандидат A снова показан в какой-то B (значит, не просмотрен -> почти наверняка не позитив);
  in_earlier_cands — кандидат A уже показывался в более ранней ленте (законный сигнал из прошлого).
Также: события, случившиеся между A и B (верх истории B до первого события, известного A).

    python -I src/leaks1b.py reports/leaks1b.txt
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from metric import ndcg_per_feed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))


def load(split):
    cols = ["feed_id", "timestamp", "user_id", "item_id", "history__item_id", "history__event_type"] + (["target"] if split == "val" else [])
    return pl.read_parquet(sorted((DATA / split / "impressions").glob("*.parquet")), columns=cols)


def flags(d):
    multi = d.group_by("user_id").agg(pl.len().alias("nf")).filter(pl.col("nf") >= 2)["user_id"]
    m = d.filter(pl.col("user_id").is_in(multi.implode()))
    cand = m.select("feed_id", "user_id", "timestamp", "item_id").explode("item_id")
    hist = m.select("user_id", pl.col("timestamp").alias("ts_b"), pl.col("feed_id").alias("fb"), "history__item_id", "history__event_type").explode(
        ["history__item_id", "history__event_type"]).rename({"history__item_id": "item_id", "history__event_type": "et"})
    later_hist = cand.join(hist, on=["user_id", "item_id"]).filter(pl.col("ts_b") > pl.col("timestamp")).group_by("feed_id", "item_id").agg(
        pl.lit(True).alias("in_later_hist"), pl.col("et").min().alias("et_later"))
    c2 = cand.select("user_id", pl.col("timestamp").alias("ts_b"), "item_id")
    jc = cand.join(c2, on=["user_id", "item_id"])
    later_c = jc.filter(pl.col("ts_b") > pl.col("timestamp")).group_by("feed_id", "item_id").agg(pl.lit(True).alias("in_later_cands"))
    earlier_c = jc.filter(pl.col("ts_b") < pl.col("timestamp")).group_by("feed_id", "item_id").agg(pl.lit(True).alias("in_earlier_cands"))
    has_later = m.sort("timestamp").group_by("user_id").agg(pl.col("feed_id"), pl.col("timestamp"))
    f = cand.join(later_hist, on=["feed_id", "item_id"], how="left").join(later_c, on=["feed_id", "item_id"], how="left").join(
        earlier_c, on=["feed_id", "item_id"], how="left").fill_null(False)
    last_ts = m.group_by("user_id").agg(pl.col("timestamp").max().alias("last_ts"))
    f = f.join(last_ts, on="user_id").with_columns(has_later_feed=pl.col("timestamp") < pl.col("last_ts"))
    gaps = m.sort("user_id", "timestamp").with_columns(gap=pl.col("timestamp").diff().over("user_id")).filter(pl.col("gap").is_not_null())["gap"]
    return f, gaps


for split in ("val", "test"):
    d = load(split)
    f, gaps = flags(d)
    n_feeds = d.height
    p(f"== {split}: лент у пользователей с >=2 лентами: {f['feed_id'].n_unique()} из {n_feeds}; из них есть более поздняя лента: "
      f"{f.filter(pl.col('has_later_feed'))['feed_id'].n_unique()}")
    p(f"  интервал между соседними лентами пользователя, мин: медиана={gaps.median() / 60:.1f}, p10={gaps.quantile(0.1) / 60:.1f}, p90={gaps.quantile(0.9) / 60:.1f}")
    ff = f.filter(pl.col("has_later_feed"))
    p(f"  кандидаты лент, у которых есть более поздняя: {len(ff)}; в истории позже: {ff['in_later_hist'].mean():.4f}; снова показаны позже: "
      f"{ff['in_later_cands'].mean():.4f}; уже показывались раньше: {f['in_earlier_cands'].mean():.4f}")
    if split == "val":
        t = d.select("feed_id", "item_id", "target").explode(["item_id", "target"])
        fv = ff.join(t, on=["feed_id", "item_id"])
        for c in ("in_later_hist", "in_later_cands"):
            p(f"  {c}: доля позитивов если да/нет: {fv.filter(pl.col(c))['target'].mean():.4f} / {fv.filter(~pl.col(c))['target'].mean():.4f};  "
              f"доля позитивов, которые помечены: {fv.filter(pl.col('target') == 1)[c].mean():.4f}")
        fe = f.join(t, on=["feed_id", "item_id"])
        p(f"  in_earlier_cands (законно, из прошлого): доля позитивов да/нет: {fe.filter(pl.col('in_earlier_cands'))['target'].mean():.4f} / "
          f"{fe.filter(~pl.col('in_earlier_cands'))['target'].mean():.4f}")
        p("  тип события позже в истории для позитивов/негативов: " + str(
            fv.filter(pl.col("in_later_hist")).group_by("et_later", "target").agg(pl.len()).sort("et_later", "target").rows()))
        # эффект на NDCG: поверх v1-подобного бленда
        v = pl.read_parquet(ROOT / "features/val/*.parquet", columns=["feed_id", "item_id", "target"]).sort(["feed_id", "item_id"])
        z = lambda s: v.select(pl.Series("s", s), "feed_id").select((pl.col("s") - pl.col("s").mean().over("feed_id")) / (pl.col("s").std().over("feed_id") + 1e-9))["s"].to_numpy()  # noqa: E731
        lp = lambda r: v.select("feed_id", "item_id").join(pl.read_parquet(ROOT / f"runs/{r}/val_pred.parquet"), on=["feed_id", "item_id"], how="left", maintain_order="left")["pred"].to_numpy()  # noqa: E731
        base = z(lp("tr64_all_binary_pos")) + z(lp("tr64_all_xendcg")) + z(lp("valcv_all"))
        fl = v.select("feed_id", "item_id").join(f.select("feed_id", "item_id", "in_later_hist", "in_later_cands", "in_earlier_cands"),
                                                 on=["feed_id", "item_id"], how="left", maintain_order="left").fill_null(False)
        fid, y = v["feed_id"].to_numpy(), v["target"].to_numpy()
        _, nb = ndcg_per_feed(fid, y, base)
        for name, s in [("+ в истории позже", base + 100 * fl["in_later_hist"].to_numpy()),
                        ("- снова показан позже", base - 100 * fl["in_later_cands"].to_numpy()),
                        ("оба правила", base + 100 * fl["in_later_hist"].to_numpy() - 100 * fl["in_later_cands"].to_numpy()),
                        ("законное: - показан раньше", base - 1.0 * fl["in_earlier_cands"].to_numpy())]:
            _, ns = ndcg_per_feed(fid, y, s)
            dlt = ns - nb
            p(f"  NDCG val {name}: {nb.mean():.5f} -> {ns.mean():.5f} ({dlt.mean():+.5f}); лент изменилось: {(np.abs(dlt) > 1e-12).sum()}")

Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")
