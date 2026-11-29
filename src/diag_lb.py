"""Диагностика расхождения val vs public: пайплайн test, состав лент, дрейф по времени."""
import sys
from pathlib import Path
import numpy as np
import polars as pl
sys.path.insert(0, str(Path(__file__).parent))
from metric import ndcg_per_feed
from protocol import split_masks

ROOT = Path(__file__).resolve().parents[1]
out = []
p = lambda *a: out.append(" ".join(str(x) for x in a))  # noqa: E731

# --- 1. пайплайн на test: связь предсказаний с сильным признаком такая же, как на val?
for split in ("val", "test"):
    f = pl.read_parquet(ROOT / f"features/{split}/*.parquet", columns=["feed_id", "item_id", "timestamp", "M", "H", "f1", "h_max_last8", "u_cos", "emb_missing"])
    pr = pl.read_parquet(ROOT / f"runs/tr64_all_binary_pos/{'val' if split == 'val' else 'test'}_pred.parquet")
    d = f.join(pr, on=["feed_id", "item_id"], how="inner")
    p(f"[{split}] rows={len(d)} spearman(pred,h_max_last8)={d.select(pl.corr('pred','h_max_last8',method='spearman')).item():.3f} "
      f"spearman(pred,f1)={d.select(pl.corr('pred','f1',method='spearman')).item():.3f} emb_missing={d['emb_missing'].mean():.4f} "
      f"h_max_last8 null={d['h_max_last8'].is_null().mean():.4f} mean f1={d['f1'].mean():.3f}")
sub = pl.read_parquet(ROOT / "submissions/sub_v1_blend3.parquet")
tf = pl.read_parquet(ROOT / "features/test/*.parquet", columns=["feed_id", "item_id", "h_max_last8"])
p("[test] spearman(sub_v1 score, h_max_last8) =", round(sub.join(tf, on=["feed_id", "item_id"]).select(pl.corr("score", "h_max_last8", method="spearman")).item(), 3))

# --- 2. состав лент: val vs test public (первые ~30% test по времени)
feeds = {}
for split in ("val", "test"):
    fd = pl.read_parquet(ROOT / f"features/{split}/*.parquet", columns=["feed_id", "timestamp", "M", "H"]).unique("feed_id").sort("timestamp")
    feeds[split] = fd
te = feeds["test"]
pub_n = 8580
te_pub = te.head(pub_n)
va = feeds["val"]
for name, d in [("val", va), ("test_pub", te_pub), ("test_priv", te.tail(len(te) - pub_n))]:
    p(f"{name:>9}: feeds={len(d)} M med={d['M'].median():.0f} mean={d['M'].mean():.1f} share M<=20={(d['M'] <= 20).mean():.3f} M>=200={(d['M'] >= 200).mean():.3f} | H mean={d['H'].mean():.1f} H<=10={(d['H'] <= 10).mean():.3f}")

# per-feed NDCG v1-подобного бленда на val (те же модели) + случайный порядок
v = pl.read_parquet(ROOT / "features/val/*.parquet", columns=["feed_id", "item_id", "target", "timestamp", "M"]).sort(["feed_id", "item_id"])
z = lambda s: v.select(pl.Series("s", s), "feed_id").select((pl.col("s") - pl.col("s").mean().over("feed_id")) / (pl.col("s").std().over("feed_id") + 1e-9))["s"].to_numpy()  # noqa: E731
lp = lambda r: v.select("feed_id", "item_id").join(pl.read_parquet(ROOT / f"runs/{r}/val_pred.parquet"), on=["feed_id", "item_id"], how="left", maintain_order="left")["pred"].to_numpy()  # noqa: E731
s_v1 = z(lp("tr64_all_binary_pos")) + z(lp("tr64_all_xendcg")) + z(lp("valcv_all"))
fv, yv = v["feed_id"].to_numpy(), v["target"].to_numpy()
ids, nd = ndcg_per_feed(fv, yv, s_v1)
rng = np.random.default_rng(0)
_, nd_rand = ndcg_per_feed(fv, yv, rng.random(len(v)))
fm = v.group_by("feed_id").agg(pl.col("M").first(), pl.col("timestamp").first(), npos=pl.col("target").sum()).sort("feed_id")
assert (fm["feed_id"].to_numpy() == ids).all()
M = fm["M"].to_numpy()
bins = np.array([5, 10, 20, 40, 70, 100, 150, 200, 250, 301])
bv = np.digitize(M, bins) - 1
bt = np.digitize(te_pub["M"].to_numpy(), bins) - 1
wt = np.bincount(bt, minlength=len(bins)) / len(bt)
wv = np.bincount(bv, minlength=len(bins)) / len(bv)
w = (wt / np.maximum(wv, 1e-9))[bv]
p(f"\nval v1-like NDCG: plain={nd.mean():.4f}  reweighted to test_pub M-mix={np.average(nd, weights=w):.4f}")
p(f"val random NDCG:  plain={nd_rand.mean():.4f}  reweighted={np.average(nd_rand, weights=w):.4f}")
p("NDCG by M bucket (val, v1-like): " + "; ".join(f"[{bins[i]},{bins[i + 1]}): {nd[bv == i].mean():.3f} (val {wv[i]:.3f} / pub {wt[i]:.3f})" for i in range(len(bins) - 1) if (bv == i).any()))

# --- 3. дрейф по времени внутри val: по половинам дня/часам
ts = fm["timestamp"].to_numpy()
hour = ((ts + 3 * 3600) // 3600) % 24
day = (ts + 3 * 3600) // 86400
for dd in np.unique(day):
    m = day == dd
    if m.sum() > 100:
        p(f"day {dd}: feeds={m.sum()} NDCG={nd[m].mean():.4f} random={nd_rand[m].mean():.4f} lift={nd[m].mean() - nd_rand[m].mean():.4f}")
for lo, hi in [(0, 6), (6, 12), (12, 18), (18, 24)]:
    m = (hour >= lo) & (hour < hi)
    p(f"MSK hours {lo:02d}-{hi:02d}: feeds={m.sum()} NDCG={nd[m].mean():.4f} random={nd_rand[m].mean():.4f}")
Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")
