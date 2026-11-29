"""Поиск утечек и доп. анализ, часть 3 (val/test).

L9  события по объявлению в историях ДРУГИХ пользователей за период val+test (до и после момента ленты)
L10 точные дубликаты: кандидат с тем же вектором, что объявление из истории пользователя / другой кандидат ленты
A4  разбор ошибок v1-подобного бленда: где стоят позитивы и чем «трудные» отличаются от «лёгких»

    python -I src/leaks3.py reports/leaks3.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from metric import ndcg, ndcg_per_feed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))
    Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")


def read(split, cols):
    return pl.read_parquet(sorted((DATA / split / "impressions").glob("*.parquet")), columns=cols)


def signal(fe, col, name):
    d = fe.with_columns(r=pl.col(col).rank("average").over("feed_id"), M=pl.len().over("feed_id"))
    u = d.filter(pl.col("target") == 1).select((pl.col("r") - 0.5) / pl.col("M")).to_series().to_numpy()
    s = fe[col].to_numpy().astype(np.float64) + np.random.default_rng(0).random(len(fe)) * 1e-9
    # парный эффект внутри лент, где есть и нулевые, и ненулевые кандидаты
    g = fe.with_columns(nz=pl.col(col) > 0).group_by("feed_id").agg(
        pl.col("target").filter(pl.col("nz")).mean().alias("t1"), pl.col("target").filter(~pl.col("nz")).mean().alias("t0")).drop_nulls()
    p(f"  {name:<40} доля>0={(fe[col] > 0).mean():.4f}  mean u позитивов={u.mean():.4f}  NDCG={ndcg(fe['feed_id'].to_numpy(), fe['target'].to_numpy(), s):.4f}  "
      f"внутри лент: доля позитивов при >0 / =0: {g['t1'].mean():.4f} / {g['t0'].mean():.4f} (лент {len(g)})")


val = read("val", ["feed_id", "timestamp", "user_id", "item_id", "item_id__embedding_idx", "target", "history__item_id",
                   "history__event_type", "history__item_id__embedding_idx"])
test = read("test", ["feed_id", "timestamp", "user_id", "item_id", "history__item_id", "history__event_type"])
fv = val.select("feed_id", "timestamp", "user_id", "item_id", "target").explode(["item_id", "target"])

# ---------------- L9
p("== L9. События по объявлению в историях других пользователей (val+test)")
H = pl.concat([d.select("user_id", pl.col("timestamp").alias("ts_b"), "history__item_id", "history__event_type").explode(
    ["history__item_id", "history__event_type"]) for d in (val, test)]).rename({"history__item_id": "item_id", "history__event_type": "et"}).drop_nulls()
H = H.filter(pl.col("item_id").is_in(fv["item_id"].unique().implode()))
j = fv.select("feed_id", "user_id", "timestamp", "item_id").join(H, on="item_id").filter(pl.col("user_id") != pl.col("user_id_right"))
agg = j.group_by("feed_id", "item_id").agg(
    pl.len().alias("h_all"),
    (pl.col("ts_b") <= pl.col("timestamp")).sum().alias("h_past"),
    (pl.col("ts_b") > pl.col("timestamp")).sum().alias("h_future"),
    *[(pl.col("et") == e).sum().alias(f"h_et{e}") for e in range(1, 11)],
    *[((pl.col("et") == e) & (pl.col("ts_b") > pl.col("timestamp"))).sum().alias(f"hf_et{e}") for e in (1, 2, 3, 4, 5, 6)])
fe = fv.join(agg, on=["feed_id", "item_id"], how="left").fill_null(0)
for c in ["h_all", "h_past", "h_future"] + [f"h_et{e}" for e in range(1, 11)] + [f"hf_et{e}" for e in (1, 2, 3, 4, 5, 6)]:
    signal(fe, c, c)
# сколько раз объявление было кандидатом в других лентах val+test (экспозиция)
C = pl.concat([fv.select("feed_id", "item_id"), test.select("feed_id", pl.col("item_id")).explode("item_id")])
cc = C.group_by("item_id").agg(pl.len().alias("n_cand"))
fe = fe.join(cc, on="item_id").with_columns(n_other=pl.col("n_cand") - 1)
signal(fe, "n_other", "кандидат в других лентах val+test")

# ---------------- L10
p("== L10. Точные дубликаты (одинаковый int8-вектор у разных объявлений)")
meta = json.loads((DATA / "val" / "item_embeddings" / "data.meta").read_text())
E = np.memmap(DATA / "val" / "item_embeddings" / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))
Ev = np.ascontiguousarray(E[:])
hv = pl.Series(np.fromiter((hash(r.tobytes()) for r in Ev), dtype=np.int64, count=len(Ev)))
p(f"  строк в таблице val={len(Ev)}, уникальных векторов={hv.n_unique()} (доля дублей {(1 - hv.n_unique() / len(Ev)):.4f})")
ci = val.select("feed_id", "item_id", "item_id__embedding_idx", "target").explode(["item_id", "item_id__embedding_idx", "target"]).with_columns(
    vh=pl.when(pl.col("item_id__embedding_idx") >= 0).then(pl.col("item_id__embedding_idx")).otherwise(None))
idx = ci["item_id__embedding_idx"].to_numpy()
hashes = np.where(idx >= 0, hv.to_numpy()[np.maximum(idx, 0)], 0)
ci = ci.with_columns(vh=pl.Series(hashes)).with_columns(dup_in_feed=(pl.len().over("feed_id", "vh") > 1) & (pl.col("vh") != 0))
p(f"  кандидат с точным дублем вектора в той же ленте: доля={ci['dup_in_feed'].mean():.4f}; доля позитивов да/нет="
  f"{ci.filter(pl.col('dup_in_feed'))['target'].mean():.4f}/{ci.filter(~pl.col('dup_in_feed'))['target'].mean():.4f}")
hi = val.select("feed_id", "history__item_id", "history__item_id__embedding_idx", "history__event_type").explode(
    ["history__item_id", "history__item_id__embedding_idx", "history__event_type"]).drop_nulls()
hidx = hi["history__item_id__embedding_idx"].to_numpy()
hi = hi.with_columns(vh=pl.Series(np.where(hidx >= 0, hv.to_numpy()[np.maximum(hidx, 0)], 0))).filter(pl.col("vh") != 0)
dupe = ci.filter(pl.col("vh") != 0).join(hi.group_by("feed_id", "vh").agg(pl.col("history__event_type").min().alias("et_dup")), on=["feed_id", "vh"], how="left")
p(f"  кандидат с тем же вектором, что объявление из истории пользователя: доля={dupe['et_dup'].is_not_null().mean():.4f}; доля позитивов да/нет="
  f"{dupe.filter(pl.col('et_dup').is_not_null())['target'].mean():.4f}/{dupe.filter(pl.col('et_dup').is_null())['target'].mean():.4f}")
p("    по типу события дубля в истории: " + str(dupe.filter(pl.col("et_dup").is_not_null()).group_by("et_dup").agg(
    pl.col("target").mean().round(4), pl.len()).sort("et_dup").rows()))
feat = pl.read_parquet(ROOT / "features/val/*.parquet", columns=["feed_id", "item_id", "target", "h_max", "h_max_last8"])
b = feat.with_columns(bin=pl.when(pl.col("h_max").is_null()).then(pl.lit("нет")).when(pl.col("h_max") >= 0.9999).then(pl.lit(">=0.9999"))
                      .when(pl.col("h_max") >= 0.99).then(pl.lit("0.99-0.9999")).when(pl.col("h_max") >= 0.95).then(pl.lit("0.95-0.99"))
                      .when(pl.col("h_max") >= 0.8).then(pl.lit("0.8-0.95")).otherwise(pl.lit("<0.8")))
p("  доля позитивов по max косинусу с историей: " + str(b.group_by("bin").agg(pl.col("target").mean().round(4), pl.len()).sort("bin").rows()))

# ---------------- A4
p("== A4. Разбор ошибок v1-подобного бленда на val")
v = pl.read_parquet(ROOT / "features/val/*.parquet", columns=["feed_id", "item_id", "target", "timestamp", "M", "H", "cat_cnt", "h_max_last8",
                                                               "h_max", "f1_rk", "u_cos_rk", "emb_missing", "category_id"]).sort(["feed_id", "item_id"])
z = lambda s: v.select(pl.Series("s", s), "feed_id").select((pl.col("s") - pl.col("s").mean().over("feed_id")) / (pl.col("s").std().over("feed_id") + 1e-9))["s"].to_numpy()  # noqa: E731
lp = lambda r: v.select("feed_id", "item_id").join(pl.read_parquet(ROOT / f"runs/{r}/val_pred.parquet"), on=["feed_id", "item_id"], how="left", maintain_order="left")["pred"].to_numpy()  # noqa: E731
v = v.with_columns(s=pl.Series(z(lp("tr64_all_binary_pos")) + z(lp("tr64_all_xendcg")) + z(lp("valcv_all"))))
new = pl.read_parquet(ROOT / "reports/val_new_items.parquet")
v = v.join(new, on="item_id", how="left", maintain_order="left").with_columns(
    rank=pl.col("s").rank("ordinal", descending=True).over("feed_id"), hmr=pl.col("h_max_last8").rank("ordinal", descending=True).over("feed_id"))
pos = v.filter(pl.col("target") == 1).with_columns(q=(pl.col("rank") - 1) / pl.col("M"))
p(f"  позитивов={len(pos)}; медианный ранг={pos['rank'].median()}, в топ-1={(pos['rank'] == 1).mean():.3f}, топ-3={(pos['rank'] <= 3).mean():.3f}, "
  f"топ-10={(pos['rank'] <= 10).mean():.3f}; нижняя половина ленты={(pos['q'] >= 0.5).mean():.3f}")
easy, hard = pos.filter(pl.col("q") < 0.1), pos.filter(pl.col("q") >= 0.5)
negs = v.filter(pl.col("target") == 0)
for name, e in [("категория есть в истории", pl.col("cat_cnt") > 0), ("новое объявление (нет в 64 частях train)", pl.col("new")),
                ("h_max_last8 в топ-3 ленты", pl.col("hmr") <= 3), ("f1 в верхних 20% ленты", pl.col("f1_rk") >= 0.8),
                ("u_cos в верхних 20% ленты", pl.col("u_cos_rk") >= 0.8), ("лента длиннее 100", pl.col("M") > 100), ("история < 10 событий", pl.col("H") < 10)]:
    p(f"  {name:<42} лёгкие(топ-10%)={easy.select(e.mean()).item():.3f}  трудные(низ 50%)={hard.select(e.mean()).item():.3f}  "
      f"негативы={negs.select(e.mean()).item():.3f}")
fid, y = v["feed_id"].to_numpy(), v["target"].to_numpy()
_, nd = ndcg_per_feed(fid, y, v["s"].to_numpy())
fm = v.group_by("feed_id").agg(pl.col("M").first(), (pl.col("target").sum()).alias("np"),
                               (pl.col("cat_cnt").filter(pl.col("target") == 1) > 0).all().alias("pos_cat_in_hist")).sort("feed_id")
for name, m in [("позитив в категории из истории", fm["pos_cat_in_hist"].to_numpy()), ("позитив вне категорий истории", ~fm["pos_cat_in_hist"].to_numpy())]:
    p(f"  ленты, где {name}: доля={m.mean():.3f}, NDCG={nd[m].mean():.4f}")
p(f"  потенциал: если бы во всех лентах позитив был на 1-м месте — NDCG=1.0; сейчас {nd.mean():.4f}; "
  f"доля лент с NDCG<0.35 (позитив ниже ~6-го места)={(nd < 0.35).mean():.3f}")
