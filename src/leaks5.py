"""Сколько каждый найденный сигнал добавляет поверх v1 (без обучения моделей).

score = z(v1) + w * z(сигнал), w из {0, .05, .1, .2, .3, .5, 1} выбирается по early, проверка на late (парно, 95% CI).
Сигналы:
  transd_all  — события по объявлению в историях других пользователей val+test (любое время; транзуктивно, без меток)
  transd_past — то же, только из лент раньше текущей (полностью законно)
  multi_feed  — утечка через более поздние ленты того же пользователя (+ в истории позже, - снова показан позже)
  user_poscat — категории позитивов этого пользователя в train (законно)
  repeat_pos  — объявление было позитивом у этого пользователя в train (законно)
  val_loo     — CTR объявления в других лентах val (на test это были бы метки val — законно)
  train_coec  — CTR объявления в train с поправкой на позицию (законно)

    python -I src/leaks5.py reports/leaks5.txt
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from protocol import paired, split_masks  # noqa: E402
from metric import ndcg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))
    Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")


val = pl.read_parquet(sorted((DATA / "val" / "impressions").glob("*.parquet")),
                      columns=["feed_id", "timestamp", "user_id", "item_id", "category_id", "target", "history__item_id", "history__event_type"])
test = pl.read_parquet(sorted((DATA / "test" / "impressions").glob("*.parquet")), columns=["feed_id", "timestamp", "user_id", "item_id", "history__item_id", "history__event_type"])
v = pl.read_parquet(ROOT / "features/val/*.parquet", columns=["feed_id", "item_id", "target", "timestamp"]).sort(["feed_id", "item_id"])
v = v.join(val.select("feed_id", "user_id", "item_id", "category_id").explode(["item_id", "category_id"]), on=["feed_id", "item_id"], how="left", maintain_order="left")


def z(s):
    return v.select(pl.Series("s", s, dtype=pl.Float64), "feed_id").select(
        ((pl.col("s") - pl.col("s").mean().over("feed_id")) / (pl.col("s").std().over("feed_id") + 1e-9)).fill_nan(0).fill_null(0))["s"].to_numpy()


lp = lambda r: v.select("feed_id", "item_id").join(pl.read_parquet(ROOT / f"runs/{r}/val_pred.parquet"), on=["feed_id", "item_id"], how="left", maintain_order="left")["pred"].to_numpy()  # noqa: E731
base = z(z(lp("tr64_all_binary_pos")) + z(lp("tr64_all_xendcg")) + z(lp("valcv_all")))
fid, y, ts = v["feed_id"].to_numpy(), v["target"].to_numpy(), v["timestamp"].to_numpy()
early = split_masks(ts)["early"]
sig = {}

# транзуктивная активность объявления в историях других пользователей
H = pl.concat([d.select("user_id", pl.col("timestamp").alias("ts_b"), "history__item_id").explode("history__item_id") for d in (val, test)]).rename(
    {"history__item_id": "item_id"}).drop_nulls().filter(pl.col("item_id").is_in(v["item_id"].unique().implode()))
j = v.select("feed_id", "item_id", "user_id", "timestamp").join(H, on="item_id").filter(pl.col("user_id") != pl.col("user_id_right"))
a = j.group_by("feed_id", "item_id").agg(pl.len().alias("all"), (pl.col("ts_b") <= pl.col("timestamp")).sum().alias("past"))
x = v.select("feed_id", "item_id").join(a, on=["feed_id", "item_id"], how="left", maintain_order="left").fill_null(0)
sig["transd_all"] = np.log1p(x["all"].to_numpy())
sig["transd_past"] = np.log1p(x["past"].to_numpy())

# утечка через более поздние ленты того же пользователя
def multi_flags(d):
    multi = d.group_by("user_id").agg(pl.len().alias("nf")).filter(pl.col("nf") >= 2)["user_id"]
    m = d.filter(pl.col("user_id").is_in(multi.implode()))
    cand = m.select("feed_id", "user_id", "timestamp", "item_id").explode("item_id")
    hist = m.select("user_id", pl.col("timestamp").alias("ts_b"), "history__item_id").explode("history__item_id").rename({"history__item_id": "item_id"})
    lh = cand.join(hist, on=["user_id", "item_id"]).filter(pl.col("ts_b") > pl.col("timestamp")).select("feed_id", "item_id").unique().with_columns(lh=pl.lit(1))
    c2 = cand.select("user_id", pl.col("timestamp").alias("ts_b"), "item_id")
    lc = cand.join(c2, on=["user_id", "item_id"]).filter(pl.col("ts_b") > pl.col("timestamp")).select("feed_id", "item_id").unique().with_columns(lc=pl.lit(1))
    return lh, lc


lh, lc = multi_flags(val)
x = v.select("feed_id", "item_id").join(lh, on=["feed_id", "item_id"], how="left", maintain_order="left").join(lc, on=["feed_id", "item_id"], how="left", maintain_order="left").fill_null(0)
sig["multi_feed"] = 10.0 * x["lh"].to_numpy() - 1.0 * x["lc"].to_numpy()

# прошлое пользователя в train
past = pl.scan_parquet(sorted((DATA / "train" / "impressions").glob("*.parquet"))).filter(pl.col("user_id").is_in(v["user_id"].unique().implode())).select(
    "user_id", "item_id", "category_id", "target").collect().explode(["item_id", "category_id", "target"])
pc = past.filter(pl.col("target") == 1).group_by("user_id", "category_id").agg(pl.len().alias("n"))
rp = past.group_by("user_id", "item_id").agg(pl.col("target").max().alias("wp"))
x = v.select("user_id", "item_id", "category_id").join(pc, on=["user_id", "category_id"], how="left", maintain_order="left").join(
    rp, on=["user_id", "item_id"], how="left", maintain_order="left")
sig["user_poscat"] = np.log1p(x["n"].fill_null(0).to_numpy())
sig["repeat_pos"] = (x["wp"].fill_null(-1).to_numpy() == 1).astype(float)

# CTR объявления: LOO по val и COEC по train
x = v.with_columns(n_it=pl.len().over("item_id"), t_it=pl.col("target").sum().over("item_id")).with_columns(
    loo=((pl.col("t_it") - pl.col("target")) + 0.0158 * 5) / ((pl.col("n_it") - 1) + 5))
sig["val_loo"] = np.log(x["loo"].to_numpy())
coec = pl.read_parquet(ROOT / "reports/item_coec_train.parquet")
x = v.select("item_id").join(coec, on="item_id", how="left", maintain_order="left").fill_null(0)
sig["train_coec"] = np.log((x["clk"].to_numpy() + 1.0) / (x["exp"].to_numpy() + 1.0))

W = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
p(f"База (v1-подобный бленд): early={ndcg(fid[early], y[early], base[early]):.5f} late={ndcg(fid[~early], y[~early], base[~early]):.5f}")
best_w = {}
zs = {k: z(s) for k, s in sig.items()}
for k, zs_k in zs.items():
    res = {w: ndcg(fid[early], y[early], (base + w * zs_k)[early]) for w in W}
    w = max(res, key=res.get)
    best_w[k] = w
    s = base + w * zs_k
    pr = paired(fid, y, s, base, ts)
    p(f"  {k:<12} покрытие={(sig[k] != np.median(sig[k])).mean():.3f}  w(early)={w:<4}  прирост early={res[w] - res[0]:+.5f}  "
      f"late: {pr['diff']:+.5f} [{pr['ci95'][0]:+.5f}; {pr['ci95'][1]:+.5f}]")
# все законные вместе и все вместе (веса из одиночных подборов)
for name, keys in (("законные (past, user_poscat, repeat_pos, val_loo, train_coec)", ["transd_past", "user_poscat", "repeat_pos", "val_loo", "train_coec"]),
                   ("+ транзуктивные события", ["transd_all", "user_poscat", "repeat_pos", "val_loo", "train_coec"]),
                   ("+ утечка через поздние ленты", ["transd_all", "user_poscat", "repeat_pos", "val_loo", "train_coec", "multi_feed"])):
    s = base + sum(best_w[k] * zs[k] for k in keys)
    pr = paired(fid, y, s, base, ts)
    pe = paired(fid, y, s, base, ts, part="early")
    p(f"  ВМЕСТЕ {name}: early {pe['diff']:+.5f}, late {pr['diff']:+.5f} [{pr['ci95'][0]:+.5f}; {pr['ci95'][1]:+.5f}]")
