"""EDA-2: пересечение item_id между частями, популярность, связь событий истории с таргетом."""
import sys
from pathlib import Path
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1] / "data" / "competition"
out = []
p = lambda *a: out.append(" ".join(str(x) for x in a))
load = lambda s, n=None: pl.read_parquet(sorted((ROOT / s / "impressions").glob("*.parquet"))[:n])

val, test = load("val"), load("test")
tr = pl.scan_parquet(sorted((ROOT / "train" / "impressions").glob("*.parquet"))[:128]).select("item_id", "target", "history__item_id", "history__event_type").collect()
trc = tr.select("item_id", "target").explode(["item_id", "target"])
tr_items = trc.group_by("item_id").agg(n=pl.len(), pos=pl.col("target").sum())
trh = tr.select("history__item_id", "history__event_type").explode(["history__item_id", "history__event_type"]).rename({"history__item_id": "item_id", "history__event_type": "et"})
p(f"train(128 parts): cand rows={len(trc)}, unique cand items={len(tr_items)}, hist rows={len(trh)}")

vc = val.select("feed_id", "item_id", "target").explode(["item_id", "target"])
tc = test.select("feed_id", "item_id").explode("item_id")
for name, d in [("val", vc), ("test", tc)]:
    p(f"{name}: share cand items seen as train cand = {d['item_id'].is_in(tr_items['item_id'].implode()).mean():.3f}; in train history = {d['item_id'].is_in(trh['item_id'].unique().implode()).mean():.3f}")
p(f"test: share cand items seen as val cand = {tc['item_id'].is_in(vc['item_id'].implode()).mean():.3f}")

# popularity inside the same split (transductive): how many feeds in the split contain the item
for name, d in [("val", vc)]:
    cnt = d.group_by("item_id").agg(c=pl.len())
    dd = d.join(cnt, on="item_id")
    p(f"{name}: target rate by #feeds containing item in same split: " + str(dd.group_by(pl.col("c").clip(1, 6)).agg(pl.col("target").mean(), pl.len()).sort("c").rows()))

# train item CTR as feature for val
dd = vc.join(tr_items, on="item_id", how="left").with_columns(ctr=(pl.col("pos") + 0.02 * 5) / (pl.col("n") + 5))
p("val target by train item n buckets: " + str(dd.group_by(pl.col("n").fill_null(0).clip(0, 20)).agg(pl.col("target").mean(), pl.len()).sort("n").rows()))

# history events of other users on candidate item (all splits' histories)
vh = val.select("history__item_id", "history__event_type").explode(["history__item_id", "history__event_type"]).rename({"history__item_id": "item_id", "history__event_type": "et"})
th = test.select("history__item_id", "history__event_type").explode(["history__item_id", "history__event_type"]).rename({"history__item_id": "item_id", "history__event_type": "et"})
allh = pl.concat([trh, vh, th]).group_by(["item_id", "et"]).agg(c=pl.len()).pivot(on="et", index="item_id", values="c").fill_null(0)
cols = [c for c in allh.columns if c != "item_id"]
dd = vc.join(allh, on="item_id", how="left").fill_null(0)
p("val: AUC of history-event counts of candidate item (all users):")
def auc(y, s):
    o = np.argsort(s, kind="mergesort"); y = y[o]; n1 = y.sum(); n0 = len(y) - n1
    r = np.arange(1, len(y) + 1); 
    # average ties roughly ignored
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
y = dd["target"].to_numpy()
for c in sorted(cols, key=int):
    s = dd[c].to_numpy().astype(float) + np.random.default_rng(0).random(len(y)) * 1e-3
    p(f"   et={c}: AUC={auc(y, s):.4f} share>0={(dd[c] > 0).mean():.3f}")

# event type & source in own history vs feed positives count
p("val: mean #positives per feed by H bucket: " + str(val.with_columns(H=pl.col("history__item_id").list.len(), P=pl.col("target").list.sum(), M=pl.col("item_id").list.len()).group_by((pl.col("H") // 64)).agg(pl.col("P").mean().alias("pmean"), (pl.col("P") / pl.col("M")).mean().alias("rate")).sort("H").rows()))
p("val: pos rate by M bucket: " + str(val.with_columns(P=pl.col("target").list.sum(), M=pl.col("item_id").list.len()).group_by((pl.col("M") // 50)).agg((pl.col("P") / pl.col("M")).mean().alias("rate"), pl.col("P").mean().alias("pmean"), pl.len()).sort("M").rows()))
Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")
