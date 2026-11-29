"""Ожидаемый NDCG на public/private: перевзвешивание лент val под состав test (длина ленты x время суток)."""
import sys
from pathlib import Path
import numpy as np
import polars as pl
sys.path.insert(0, str(Path(__file__).parent))
from metric import ndcg_per_feed

ROOT = Path(__file__).resolve().parents[1]
out = []
p = lambda *a: out.append(" ".join(str(x) for x in a))  # noqa: E731
v = pl.read_parquet(ROOT / "features/val/*.parquet", columns=["feed_id", "item_id", "target", "timestamp", "M"]).sort(["feed_id", "item_id"])
z = lambda s: v.select(pl.Series("s", s), "feed_id").select((pl.col("s") - pl.col("s").mean().over("feed_id")) / (pl.col("s").std().over("feed_id") + 1e-9))["s"].to_numpy()  # noqa: E731
lp = lambda r: v.select("feed_id", "item_id").join(pl.read_parquet(ROOT / f"runs/{r}/val_pred.parquet"), on=["feed_id", "item_id"], how="left", maintain_order="left")["pred"].to_numpy()  # noqa: E731
fv, yv = v["feed_id"].to_numpy(), v["target"].to_numpy()
scores = {
    "v1 (OOF-аналог)": z(lp("tr64_all_binary_pos")) + z(lp("tr64_all_xendcg")) + z(lp("valcv_all")),
    "v2": 0.2 * z(lp("p2_tr64_binary_pos_pa")) + 0.7 * z(lp("p2_tr64_binary_pos_cv_pa")) + 0.1 * z(lp("nn_h32_pal")),
    "v2_alt": 0.6 * z(lp("p2_tr64_binary_pos_pa")) + 0.4 * z(lp("nn_h32_pal")),
    "random": np.random.default_rng(0).random(len(v)),
}
fm = v.group_by("feed_id").agg(pl.col("M").first(), pl.col("timestamp").first()).sort("feed_id")
bins = np.array([5, 10, 20, 40, 70, 100, 150, 200, 250, 301])
key = lambda M, ts: (np.digitize(M, bins) - 1) * 4 + ((((ts + 3 * 3600) // 3600) % 24) // 6)  # noqa: E731
kv = key(fm["M"].to_numpy(), fm["timestamp"].to_numpy())
te = pl.read_parquet(ROOT / "features/test/*.parquet", columns=["feed_id", "timestamp", "M"]).unique("feed_id").sort("timestamp")
parts = {"public": te.head(8580), "private": te.tail(len(te) - 8580)}
wv = np.bincount(kv, minlength=40) / len(kv)
W = {}
for name, d in parts.items():
    kt = key(d["M"].to_numpy(), d["timestamp"].to_numpy())
    wt = np.bincount(kt, minlength=40) / len(kt)
    W[name] = (wt / np.maximum(wv, 1e-9))[kv]
p(f"{'':>16} {'val':>7} {'->public':>9} {'->private':>10}")
for name, s in scores.items():
    _, nd = ndcg_per_feed(fv, yv, s)
    p(f"{name:>16} {nd.mean():7.4f} {np.average(nd, weights=W['public']):9.4f} {np.average(nd, weights=W['private']):10.4f}")
p("факт public для v1: 0.3605")
Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")
