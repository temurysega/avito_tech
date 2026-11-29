"""Когда «отрезана» история ленты: нет ли в ней событий ПОСЛЕ показа (утечка) и обновляется ли она в течение дня.

Пары соседних лент одного пользователя в train (A раньше B):
  - доля пар с полностью одинаковой историей (в один день / в разные дни);
  - доля позитивов A, видимых в истории B, в зависимости от интервала;
  - пересечение кандидатов ленты с её собственной историей (должно быть 0).

    python -I src/leaks6.py reports/leaks6.txt
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
TRF = sorted((DATA / "train" / "impressions").glob("*.parquet"))
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))
    Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")


u = pl.scan_parquet(TRF).select("user_id").collect().group_by("user_id").agg(pl.len().alias("nf")).filter(pl.col("nf") >= 2)
users = u.sample(n=30000, seed=1)["user_id"]
mt = pl.scan_parquet(TRF).filter(pl.col("user_id").is_in(users.implode())).select(
    "feed_id", "timestamp", "user_id", "item_id", "target", "history__item_id").collect().sort("user_id", "timestamp")
own = mt.select(pl.col("item_id").list.set_intersection("history__item_id").list.len().alias("n"))["n"]
p(f"train: лент={len(mt)}; кандидат встречается в собственной истории ленты: доля лент={(own > 0).mean():.5f}")
ms = mt.with_columns(nxt_hist=pl.col("history__item_id").shift(-1).over("user_id"), nxt_ts=pl.col("timestamp").shift(-1).over("user_id")).filter(
    pl.col("nxt_ts").is_not_null())
same_hist = (ms["history__item_id"] == ms["nxt_hist"]).to_numpy() if False else np.array(
    [a == b for a, b in zip(ms["history__item_id"].to_list(), ms["nxt_hist"].to_list())])
gap = (ms["nxt_ts"] - ms["timestamp"]).to_numpy()
d1 = (ms["timestamp"].to_numpy() + 3 * 3600) // 86400
d2 = (ms["nxt_ts"].to_numpy() + 3 * 3600) // 86400
pos = ms.select("feed_id", "item_id", "target", "nxt_hist").explode(["item_id", "target"]).filter(pl.col("target") == 1).with_columns(
    seen=pl.col("nxt_hist").list.contains(pl.col("item_id")))
seen_feed = pos.group_by("feed_id").agg(pl.col("seen").mean())
ms = ms.join(seen_feed, on="feed_id", how="left")
seen = ms["seen"].to_numpy()
for lab, m in (("тот же день МСК", d1 == d2), ("разные дни", d1 != d2)):
    p(f"  {lab}: пар={m.sum()}, история полностью совпадает={same_hist[m].mean():.3f}, доля позитивов A в истории B={np.nanmean(seen[m]):.3f}")
for lo, hi in ((0, 60), (60, 600), (600, 3600), (3600, 4 * 3600), (4 * 3600, 12 * 3600), (12 * 3600, 86400), (86400, 3 * 86400), (3 * 86400, 10 ** 9)):
    m = (gap >= lo) & (gap < hi)
    if m.sum():
        p(f"  интервал {lo / 60:.0f}-{hi / 60:.0f} мин: пар={m.sum()}, история совпадает={same_hist[m].mean():.3f}, позитивы A в истории B={np.nanmean(seen[m]):.3f}")
# насколько верх истории B новый относительно A (сколько новых событий сверху)
newtop = []
for a, b in zip(ms["history__item_id"].head(20000).to_list(), ms["nxt_hist"].head(20000).to_list()):
    if not a or not b:
        newtop.append(np.nan)
        continue
    k = next((i for i in range(len(b)) if b[i:i + 3] == a[:3]), None)
    newtop.append(np.nan if k is None else k)
newtop = np.array(newtop)
g = gap[:len(newtop)]
for lo, hi in ((0, 600), (600, 3600), (3600, 86400), (86400, 10 ** 9)):
    m = (g >= lo) & (g < hi) & ~np.isnan(newtop)
    if m.sum():
        p(f"  новых событий сверху в истории B (интервал {lo / 60:.0f}-{hi / 60:.0f} мин): медиана={np.median(newtop[m]):.0f}, доля нулей={(newtop[m] == 0).mean():.3f}")
