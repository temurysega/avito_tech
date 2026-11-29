"""Select v4 blend weights on early randomized feeds and evaluate on the later period."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from compare import zscore
from metric import ndcg, ndcg_per_feed
from protocol import LATE_FROM_TS

KEYS = ["feed_id", "item_id"]
R2 = "r2_s8_e3"
DUP = R2 + "_dup"
FT = DUP + "_ft3e2"
TIME = DUP + "_time2"


def inputs(split):
    folder = ROOT / "data" / "competition" / split / "impressions"
    cols = ["feed_id", "timestamp", "user_id", "item_id", "history__item_id"]
    if split == "val":
        cols.append("target")
    return pl.read_parquet(folder / "*.parquet", columns=cols)


def candidate_keys(raw):
    return raw.drop("history__item_id").explode(["item_id", "target"] if "target" in raw else ["item_id"]).sort(KEYS)


def attach(k, run, split):
    d = pl.read_parquet(ROOT / "runs" / run / (split + "_pred.parquet"))
    pred = k.select(KEYS).join(d, on=KEYS, how="left", validate="1:1", maintain_order="left")["pred"]
    if pred.null_count() or not pred.is_finite().all():
        raise ValueError(f"Incomplete predictions in {run} on {split}")
    return zscore(k, pred.to_numpy())


def histories(raw):
    return (raw.select("user_id", pl.col("timestamp").alias("when"), "history__item_id")
            .explode("history__item_id").rename({"history__item_id": "item_id"}).drop_nulls())


def activity(k, h, past_only):
    use = k.select(*KEYS, "timestamp", "user_id").join(h, on="item_id").filter(pl.col("user_id") != pl.col("user_id_right"))
    if past_only:
        use = use.filter(pl.col("when") < pl.col("timestamp"))
    n = k.select(KEYS).join(use.group_by(KEYS).len(), on=KEYS, how="left", maintain_order="left")["len"].fill_null(0)
    return zscore(k, np.log1p(n.to_numpy().astype(np.float64)))


def historical_reference(k, val, test, v1):
    """Reproduce the previously submitted v3 on val, including its future-snapshot features."""
    repeated = val.filter(pl.len().over("user_id") > 1)
    c = repeated.select("feed_id", "user_id", "timestamp", "item_id").explode("item_id")
    left = k.select(KEYS)
    for rhs, col in [(histories(repeated), "in_hist"), (c.rename({"timestamp": "when"}), "shown")]:
        hits = (c.join(rhs.select("user_id", "item_id", "when"), on=["user_id", "item_id"])
                .filter(pl.col("when") > pl.col("timestamp")).select(KEYS).unique().with_columns(pl.lit(1).alias(col)))
        left = left.join(hits, on=KEYS, how="left", maintain_order="left")
    multi = left.select((10*pl.col("in_hist").fill_null(0)-pl.col("shown").fill_null(0)).alias("x"))["x"]
    trans = activity(k, pl.concat([histories(val), histories(test)]), False)
    return v1 + .1*trans + 2*zscore(k,multi.to_numpy()) + .3*attach(k,"nn_h32_pal","val")


def components(k, raw, split, matched):
    third = "valcv_all" if split == "val" else "valfull_all"
    v1 = zscore(k, sum(attach(k, name, split) for name in ("tr64_all_binary_pos", "tr64_all_xendcg", third)))
    r = attach(k, R2, split)
    d = attach(k, DUP, split)
    ft = attach(k, FT, split)
    if split == "val":
        late = k["timestamp"].to_numpy() >= LATE_FROM_TS
        # Early selection uses frozen models; late uses only adaptation fitted to earlier labels.
        ft = d.copy()
        ft[late] = attach(k.filter(pl.Series(late)), TIME, "val")
    neural = zscore(k, (r+d+ft)/3)
    past = activity(k, histories(raw), True)
    fresh = attach(k, matched, split) if matched else np.zeros_like(v1)
    return v1, neural, fresh, past


def make_score(c, w):
    core, neural, matched, past = c
    r, m = w
    return (1-r-m)*core + r*neural + m*matched + .05*past


def describe(values, mask):
    a = values[mask]
    se = np.std(a, ddof=1)/np.sqrt(len(a))
    return {"n":len(a),"mean":float(a.mean()), "ci95":[float(a.mean()-1.96*se),float(a.mean()+1.96*se)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--matched")
    ap.add_argument("--evaluate-only", action="store_true")
    a = ap.parse_args()
    val, test = inputs("val"), inputs("test")
    k = candidate_keys(val)
    c = components(k, val, "val", a.matched)
    v3 = historical_reference(k,val,test,c[0])
    f, y = k["feed_id"].to_numpy(), k["target"].to_numpy()
    early = k["timestamp"].to_numpy() < LATE_FROM_TS
    weights = [(r,m) for r in (0,.15,.30,.45,.60) for m in ((0,.10,.20,.35) if a.matched else (0,)) if r+m <= 1]
    def early_score(w):
        return ndcg(f[early],y[early],make_score(c,w)[early])
    w = max(weights,key=early_score)
    trial = make_score(c,w)
    per = lambda sc: ndcg_per_feed(f,y,sc)[1]
    t = per(trial)
    fm = k.group_by("feed_id").agg(pl.col("timestamp").first(),pl.len().alias("M")).sort("feed_id")
    late = fm["timestamp"].to_numpy() >= LATE_FROM_TS
    long_late = late & (fm["M"].to_numpy()>100)
    baseline = per(v3)
    result = {"weights":w,"matched":a.matched,"activity_weight":.05,"early":early_score(w),"late":describe(t,late),
              "v3_reference_late":float(baseline[late].mean()),"paired_late_vs_v3":describe(t-baseline,late),
              "long_late_vs_v3":describe(t-baseline,long_late),"paired_late_vs_v1":describe(t-per(c[0]),late),
              "time_check":TIME,"test_adaptation":FT}
    if a.matched:
        result["matched_single_late"]=float(per(c[2])[late].mean())
    print(json.dumps(result,indent=2),flush=True)
    if a.evaluate_only:
        return
    dest = ROOT/"submissions"/(a.name+".parquet")
    dest_report = ROOT/"reports"/(a.name+".json")
    if dest.exists() or dest_report.exists():
        raise FileExistsError(a.name)
    kt = candidate_keys(test)
    new = make_score(components(kt,test,"test",a.matched),w)
    # Integer ranks are exactly representable here and preserve the estimated order in float32.
    # item_id settles exact ties deterministically within each feed.
    out = kt.select(KEYS).with_columns(score=pl.Series(new))
    if not np.isfinite(new).all():
        raise ValueError("Non-finite score")
    out = out.with_columns(pl.col("score").rank("ordinal").over("feed_id").cast(pl.Float32))
    sample = pl.read_parquet(ROOT/"sample_submission.parquet", columns=KEYS)
    submission = sample.join(out,on=KEYS,how="left",validate="1:1",maintain_order="left")
    if len(out)!=len(sample) or submission["score"].null_count():
        raise ValueError("Candidate key mismatch")
    submission.write_parquet(dest)
    result["test_rows"]=len(out)
    result["test_feeds"]=out["feed_id"].n_unique()
    dest_report.write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
