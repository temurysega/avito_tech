"""v3 = v1 + сигналы, найденные при поиске утечек (+ нейросеть, если она выигрывает у v1).

Основа v1 на val: z(tr64_all_binary_pos) + z(tr64_all_xendcg) + z(valcv_all — OOF-аналог valfull_all); на test — с valfull_all.
Добавки (z-score внутри ленты):
  transd — log1p(число событий по объявлению в историях лент ДРУГИХ пользователей val+test) — включает будущее;
  multi  — 10 * (кандидат в истории более поздней ленты того же пользователя) - (кандидат снова показан позже) — утечка;
  nn     — nn_h32_pal (нейросеть с историей и PAL) — законно.
Веса — сетка, выбор только по early; late — парная проверка к v1.
Пишет submissions/sub_v3.parquet (все добавки) и submissions/sub_v3_safe.parquet (только законные добавки).

    python -I src/build_v3.py reports/v3.txt
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from metric import ndcg  # noqa: E402
from protocol import paired, split_masks, report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
RUNS = ROOT / "runs"
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))
    Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")


def imp(split, cols):
    return pl.read_parquet(sorted((DATA / split / "impressions").glob("*.parquet")), columns=cols)


VAL = imp("val", ["feed_id", "timestamp", "user_id", "item_id", "history__item_id"])
TEST = imp("test", ["feed_id", "timestamp", "user_id", "item_id", "history__item_id"])
keys = {
    "val": pl.read_parquet(ROOT / "features/val/*.parquet", columns=["feed_id", "item_id", "target", "timestamp"]).sort(["feed_id", "item_id"]),
    "test": pl.read_parquet(ROOT / "sample_submission.parquet").select("feed_id", "item_id"),
}
meta = {s: d.select("feed_id", "user_id", "timestamp") for s, d in (("val", VAL), ("test", TEST))}


def zf(k, s):
    """z-score внутри ленты (ленты без разброса -> 0)."""
    return k.select("feed_id").with_columns(s=pl.Series(s, dtype=pl.Float64)).select(
        ((pl.col("s") - pl.col("s").mean().over("feed_id")) / (pl.col("s").std().over("feed_id") + 1e-9)).fill_nan(0).fill_null(0))["s"].to_numpy()


def pred(k, run, split):
    f = RUNS / run / f"{split}_pred.parquet"
    return k.select("feed_id", "item_id").join(pl.read_parquet(f), on=["feed_id", "item_id"], how="left", maintain_order="left")["pred"].to_numpy()


# ---------------- транзуктивная активность: истории val+test других пользователей
H = pl.concat([d.select("user_id", pl.col("timestamp").alias("ts_b"), "history__item_id").explode("history__item_id") for d in (VAL, TEST)]).rename(
    {"history__item_id": "item_id"}).drop_nulls()


def transd(split):
    k = keys[split]
    c = k.select("feed_id", "item_id").join(meta[split], on="feed_id", how="left", maintain_order="left")
    h = H.filter(pl.col("item_id").is_in(c["item_id"].unique().implode()))
    j = c.join(h, on="item_id").filter(pl.col("user_id") != pl.col("user_id_right"))
    a = j.group_by("feed_id", "item_id").agg(pl.len().alias("n"), (pl.col("ts_b") > pl.col("timestamp")).sum().alias("n_future"))
    x = c.select("feed_id", "item_id", "timestamp").join(a, on=["feed_id", "item_id"], how="left", maintain_order="left").fill_null(0)
    return np.log1p(x["n"].to_numpy()), x


def multi(split):
    d = VAL if split == "val" else TEST
    k = keys[split]
    mu = d.group_by("user_id").agg(pl.len().alias("nf")).filter(pl.col("nf") >= 2)["user_id"]
    m = d.filter(pl.col("user_id").is_in(mu.implode()))
    cand = m.select("feed_id", "user_id", "timestamp", "item_id").explode("item_id")
    hist = m.select("user_id", pl.col("timestamp").alias("ts_b"), "history__item_id").explode("history__item_id").rename({"history__item_id": "item_id"})
    lh = cand.join(hist, on=["user_id", "item_id"]).filter(pl.col("ts_b") > pl.col("timestamp")).select("feed_id", "item_id").unique().with_columns(lh=pl.lit(1))
    c2 = cand.select("user_id", pl.col("timestamp").alias("ts_b"), "item_id")
    lc = cand.join(c2, on=["user_id", "item_id"]).filter(pl.col("ts_b") > pl.col("timestamp")).select("feed_id", "item_id").unique().with_columns(lc=pl.lit(1))
    x = k.select("feed_id", "item_id").join(lh, on=["feed_id", "item_id"], how="left", maintain_order="left").join(
        lc, on=["feed_id", "item_id"], how="left", maintain_order="left").fill_null(0)
    return 10.0 * x["lh"].to_numpy() - 1.0 * x["lc"].to_numpy(), x


S = {}
for split in ("val", "test"):
    k = keys[split]
    third = "valcv_all" if split == "val" else "valfull_all"
    core = zf(k, zf(k, pred(k, "tr64_all_binary_pos", split)) + zf(k, pred(k, "tr64_all_xendcg", split)) + zf(k, pred(k, third, split)))
    t_sig, tx = transd(split)
    m_sig, mx = multi(split)
    S[split] = {"core": core, "transd": zf(k, t_sig), "multi": zf(k, m_sig), "nn": zf(k, pred(k, "nn_h32_pal", split))}
    ts = k.join(meta[split], on="feed_id", how="left", maintain_order="left")["timestamp"].to_numpy() if split == "test" else k["timestamp"].to_numpy()
    order = np.argsort(meta[split].sort("timestamp")["timestamp"].to_numpy())
    cut = np.sort(meta[split]["timestamp"].to_numpy())[int(0.3 * meta[split].height)]
    for lab, msk in (("первые 30% лент", ts < cut), ("остальные 70%", ts >= cut)):
        p(f"[{split}] {lab}: кандидатов с активностью в историях других={float((tx['n'].to_numpy()[msk] > 0).mean()):.4f} "
          f"(из них из будущих лент: {float((tx['n_future'].to_numpy()[msk] > 0).mean()):.4f}); помечено утечкой поздних лент={float((mx['lh'].to_numpy()[msk] > 0).mean()):.5f}")

# ---------------- подбор весов на early, проверка на late
k = keys["val"]
fid, y, ts = k["feed_id"].to_numpy(), k["target"].to_numpy(), k["timestamp"].to_numpy()
early = split_masks(ts)["early"]
V = S["val"]
p(f"v1-подобная основа на val: {report(fid, y, V['core'], ts)}")
grids = {"transd": (0, 0.05, 0.1, 0.15, 0.2, 0.3), "multi": (0, 0.5, 1.0, 2.0), "nn": (0, 0.1, 0.2, 0.3, 0.4, 0.6)}


def score(Sd, w):
    return Sd["core"] + sum(w[c] * Sd[c] for c in w)


results = {}
for name, comps in (("v3", ("transd", "multi", "nn")), ("v3_safe", ("nn",))):
    best, best_val = None, -1
    for ws in itertools.product(*[grids[c] for c in comps]):
        w = dict(zip(comps, ws))
        v = ndcg(fid[early], y[early], score(V, w)[early])
        if v > best_val:
            best, best_val = w, v
    s = score(V, best)
    pr_late, pr_early = paired(fid, y, s, V["core"], ts), paired(fid, y, s, V["core"], ts, part="early")
    results[name] = best
    p(f"{name}: веса (по early)={best}; к v1 на early {pr_early['diff']:+.5f}; на late {pr_late['diff']:+.5f} "
      f"[{pr_late['ci95'][0]:+.5f}; {pr_late['ci95'][1]:+.5f}]; протокол {report(fid, y, s, ts)}")
    # устойчивость: соседние веса
    for c in comps:
        for alt in grids[c]:
            if alt == best[c]:
                continue
            w2 = dict(best)
            w2[c] = alt
            p(f"    {c}={alt}: late к v1 {paired(fid, y, score(V, w2), V['core'], ts)['diff']:+.5f}")
# отдельные вклады при выбранных весах v3
for c in results["v3"]:
    w = {cc: (results["v3"][cc] if cc == c else 0) for cc in results["v3"]}
    p(f"  только {c} (w={results['v3'][c]}): late к v1 {paired(fid, y, score(V, w), V['core'], ts)['diff']:+.5f}")

# ---------------- сабмиты
kt = keys["test"]
rng = np.random.default_rng(0)
for name, w in results.items():
    s = score(S["test"], w) + rng.random(len(kt)) * 1e-5
    kt.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)).with_columns(score=pl.Series(s, dtype=pl.Float32)).write_parquet(
        ROOT / "submissions" / f"sub_{name}.parquet")
    p(f"сохранён submissions/sub_{name}.parquet, веса {w}")
(ROOT / "reports" / "v3_weights.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
# согласованность с v1 на test
v1 = kt.join(pl.read_parquet(ROOT / "submissions/sub_v1_blend3.parquet"), on=["feed_id", "item_id"], how="left", maintain_order="left")["score"].to_numpy()
for name in results:
    s3 = pl.read_parquet(ROOT / "submissions" / f"sub_{name}.parquet")["score"].to_numpy()
    x = kt.with_columns(a=pl.Series(v1), b=pl.Series(s3)).with_columns(ra=pl.col("a").rank().over("feed_id"), rb=pl.col("b").rank().over("feed_id"))
    c = x.group_by("feed_id").agg(pl.corr("ra", "rb")).drop_nulls()["ra"].mean()
    p(f"  test: средняя внутриленточная корреляция рангов {name} с v1 = {c:.4f}")
