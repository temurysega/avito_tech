"""Поиск утечек и доп. анализ, часть 2 — масштаб всего train (512 частей).

A1  пользователи val/test в train; их прошлые метки как сигнал (законно: train раньше val/test)
L6  когда считается эмбеддинг пользователя: меняется ли он между лентами одного пользователя
A3  смысл типов событий: кандидат ленты A, попавший в историю более поздней ленты B того же пользователя (train)
A2  CTR объявления в train с поправкой на позицию (COEC) и как сигнал для val
L5  совпадают ли векторы одного объявления в таблицах train и val

    python -I src/leaks2.py reports/leaks2.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from metric import ndcg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
TRF = sorted((DATA / "train" / "impressions").glob("*.parquet"))
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))
    Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")


def read(split, cols):
    return pl.read_parquet(sorted((DATA / split / "impressions").glob("*.parquet")), columns=cols)


def rank_u(fe, col):
    """Нормированный ранг позитивов внутри ленты по col (0.5 = нет связи) и NDCG при сортировке по col."""
    d = fe.with_columns(r=pl.col(col).rank("average").over("feed_id"), M=pl.len().over("feed_id"))
    u = d.filter(pl.col("target") == 1).select((pl.col("r") - 0.5) / pl.col("M")).to_series().to_numpy()
    rng = np.random.default_rng(0)
    s = fe[col].to_numpy().astype(np.float64) + rng.random(len(fe)) * 1e-9
    return u.mean(), ndcg(fe["feed_id"].to_numpy(), fe["target"].to_numpy(), s)


val = read("val", ["feed_id", "timestamp", "user_id", "item_id", "category_id", "target", "item_id__embedding_idx"])
test = read("test", ["feed_id", "timestamp", "user_id", "item_id"])
fv = val.explode(["item_id", "category_id", "target", "item_id__embedding_idx"])

# ---------------- A1: пользователи
tru = pl.scan_parquet(TRF).select("feed_id", "timestamp", "user_id").collect()
p(f"== A1. train: лент={len(tru)}, пользователей={tru['user_id'].n_unique()}, лент на пользователя={len(tru) / tru['user_id'].n_unique():.2f}")
nf = tru.group_by("user_id").agg(pl.len().alias("nf"))
p("  распределение числа лент на пользователя в train: " + str(nf.group_by(pl.col("nf").clip(1, 10)).agg(pl.len()).sort("nf").rows()))
for name, d in (("val", val), ("test", test)):
    us = d["user_id"].unique()
    inn = us.is_in(tru["user_id"].unique().implode())
    p(f"  {name}: пользователей={len(us)}, есть в train={inn.mean():.3f}; лент от таких пользователей={d['user_id'].is_in(tru['user_id'].unique().implode()).mean():.3f}")

# прошлые метки пользователей val в train
vu = val["user_id"].unique()
past = pl.scan_parquet(TRF).filter(pl.col("user_id").is_in(vu.implode())).select(
    "user_id", "item_id", "category_id", "target").collect().explode(["item_id", "category_id", "target"])
pos_cat = past.filter(pl.col("target") == 1).group_by("user_id", "category_id").agg(pl.len().alias("n_pos_cat"))
shown = past.group_by("user_id", "item_id").agg(pl.len().alias("n_shown"), pl.col("target").max().alias("was_pos"))
p(f"  у пользователей val в train: строк={len(past)}, позитивов={past['target'].sum()}")
fe = fv.join(pos_cat, on=["user_id", "category_id"], how="left").join(shown, on=["user_id", "item_id"], how="left").with_columns(
    pl.col("n_pos_cat").fill_null(0), pl.col("n_shown").fill_null(0), pl.col("was_pos").fill_null(-1))
p(f"  val: кандидат в категории, где у пользователя были позитивы в train: доля={(fe['n_pos_cat'] > 0).mean():.4f}; "
  f"доля позитивов да/нет={fe.filter(pl.col('n_pos_cat') > 0)['target'].mean():.4f}/{fe.filter(pl.col('n_pos_cat') == 0)['target'].mean():.4f}")
p(f"  val: кандидат уже показывался этому пользователю в train: доля={(fe['n_shown'] > 0).mean():.4f}; доля позитивов да/нет="
  f"{fe.filter(pl.col('n_shown') > 0)['target'].mean():.4f}/{fe.filter(pl.col('n_shown') == 0)['target'].mean():.4f}; был позитивом в train: {(fe['was_pos'] == 1).sum()}")
u_, nd_ = rank_u(fe, "n_pos_cat")
p(f"  n_pos_cat как сигнал внутри ленты: mean u позитивов={u_:.4f}, NDCG={nd_:.4f}")

# ---------------- L6 + A3: пользователи с несколькими лентами в train
multi = nf.filter(pl.col("nf") >= 2).sample(n=min(40000, nf.filter(pl.col("nf") >= 2).height), seed=0)["user_id"]
mt = pl.scan_parquet(TRF).filter(pl.col("user_id").is_in(multi.implode())).select(
    "feed_id", "timestamp", "user_id", "user_embedding", "item_id", "target", "pos", "history__item_id", "history__event_type").collect()
p(f"== L6/A3. выборка пользователей с >=2 лентами в train: пользователей={mt['user_id'].n_unique()}, лент={len(mt)}")
ms = mt.sort("user_id", "timestamp").with_columns(
    prev_emb=pl.col("user_embedding").shift(1).over("user_id"), prev_ts=pl.col("timestamp").shift(1).over("user_id")).filter(pl.col("prev_ts").is_not_null())
same = (np.asarray(ms["user_embedding"].to_list(), dtype=np.int8) == np.asarray(ms["prev_emb"].to_list(), dtype=np.int8)).all(1)
gap = (ms["timestamp"] - ms["prev_ts"]).to_numpy()
day_now = (ms["timestamp"].to_numpy() + 3 * 3600) // 86400
day_prev = (ms["prev_ts"].to_numpy() + 3 * 3600) // 86400
p(f"  соседние ленты пользователя: эмбеддинг одинаковый в {same.mean():.3f} случаев")
for lab, m in (("в один день МСК", day_now == day_prev), ("в разные дни", day_now != day_prev)):
    p(f"    {lab}: пар={m.sum()}, эмбеддинг одинаковый={same[m].mean():.3f}")
for lo, hi in ((0, 600), (600, 3600), (3600, 6 * 3600), (6 * 3600, 86400), (86400, 10 ** 9)):
    m = (gap >= lo) & (gap < hi)
    if m.sum():
        p(f"    интервал {lo // 60}-{hi // 60} мин: пар={m.sum()}, одинаковый={same[m].mean():.3f}")
# при каком часе МСК меняется эмбеддинг (для пар в разные дни с изменением)
chg = (~same) & (day_now == day_prev)
hour = ((ms["timestamp"].to_numpy() + 3 * 3600) // 3600) % 24
p("  внутри одного дня эмбеддинг сменился в часы МСК (распределение): " + str(np.bincount(hour[chg], minlength=24).tolist()))

# A3: кандидат ленты A в истории более поздней ленты B того же пользователя
cand = mt.select("feed_id", "user_id", "timestamp", "item_id", "target", "pos").explode(["item_id", "target", "pos"])
hist = mt.select("user_id", pl.col("timestamp").alias("ts_b"), "history__item_id", "history__event_type").with_columns(
    hpos=pl.int_ranges(0, pl.col("history__item_id").list.len())).explode(["history__item_id", "history__event_type", "hpos"]).rename(
    {"history__item_id": "item_id", "history__event_type": "et"})
j = cand.join(hist, on=["user_id", "item_id"]).filter(pl.col("ts_b") > pl.col("timestamp"))
jj = j.group_by("feed_id", "item_id").agg(pl.col("target").first(), pl.col("et").unique().alias("ets"), pl.col("pos").first())
p(f"  кандидатов, которые позже появились в истории: {len(jj)} из {len(cand)}; доля позитивов среди них={jj['target'].mean():.3f} (база {cand['target'].mean():.4f})")
p(f"  доля позитивов train, которые позже видны в истории (если у пользователя есть более поздняя лента): "
  f"{jj['target'].sum() / max(cand.join(mt.group_by('user_id').agg(pl.col('timestamp').max().alias('lt')), on='user_id').filter((pl.col('timestamp') < pl.col('lt')) & (pl.col('target') == 1)).height, 1):.3f}")
et_tab = j.group_by("et").agg(pl.len().alias("n"), pl.col("target").mean().alias("p_target")).sort("et")
p("  P(target | тип события позже в истории): " + "; ".join(f"et{r[0]}: {r[2]:.3f} (n={r[1]})" for r in et_tab.rows()))
etp = j.filter(pl.col("target") == 1).group_by("et").agg(pl.len().alias("n")).sort("et")
p("  у позитивов, всплывших в истории, типы событий: " + str(etp.rows()))
allh = mt.select(pl.col("history__event_type").explode()).to_series().value_counts().sort("history__event_type")
p("  общая частота типов событий в истории (выборка): " + str(allh.rows()))

# ---------------- A2: COEC объявлений в train
p("== A2. CTR объявления в train с поправкой на позицию (clicks / ожидаемые клики по кривой CTR(pos))")
items_vt = pl.concat([fv.select("item_id"), test.select(pl.col("item_id").explode())]).unique()["item_id"]
curve = None
acc = []
for s in range(0, len(TRF), 32):
    d = pl.read_parquet(TRF[s:s + 32], columns=["item_id", "target", "pos"]).explode(["item_id", "target", "pos"])
    if curve is None:
        curve = d.group_by("pos").agg(pl.col("target").mean().alias("ctr_pos"))
    d = d.filter(pl.col("item_id").is_in(items_vt.implode())).join(curve, on="pos", how="left")
    acc.append(d.group_by("item_id").agg(pl.len().alias("n"), pl.col("target").sum().alias("clk"), pl.col("ctr_pos").sum().alias("exp")))
coec = pl.concat(acc).group_by("item_id").agg(pl.col("n").sum(), pl.col("clk").sum(), pl.col("exp").sum())
coec.write_parquet(ROOT / "reports" / "item_coec_train.parquet")
fe = fv.join(coec, on="item_id", how="left").with_columns(pl.col("n").fill_null(0), pl.col("clk").fill_null(0), pl.col("exp").fill_null(0.0)).with_columns(
    coec=(pl.col("clk") + 1.0) / (pl.col("exp") + 1.0))
p(f"  кандидатов val с историей показов в train: {(fe['n'] > 0).mean():.3f}; с >=20 показами: {(fe['n'] >= 20).mean():.3f}")
u_, nd_ = rank_u(fe, "coec")
p(f"  COEC (сглаженный) как сигнал внутри ленты: mean u позитивов={u_:.4f}, NDCG={nd_:.4f} (случайный ~0.290)")
fe2 = fe.filter(pl.col("n") >= 20)
q = fe2.with_columns(b=pl.col("coec").qcut(5, labels=[str(i) for i in range(5)], allow_duplicates=True)).group_by("b").agg(
    pl.col("target").mean(), pl.len()).sort("b")
p("  доля позитивов по квинтилям COEC (объявления с >=20 показами в train): " + str([(r[0], round(r[1], 4), r[2]) for r in q.rows()]))
# сравнение с f-признаками
ff = pl.read_parquet(ROOT / "features/val/*.parquet", columns=["feed_id", "item_id", "f1", "f2", "f3", "f4", "f5"])
x = fe.join(ff, on=["feed_id", "item_id"]).filter(pl.col("n") >= 20)
p("  spearman(COEC, f1..f5): " + str([round(x.select(pl.corr("coec", c, method="spearman")).item(), 3) for c in ["f1", "f2", "f3", "f4", "f5"]]))

# LOO CTR внутри val (случайный показ, честный CTR)
loo = fv.with_columns(n_it=pl.len().over("item_id"), t_it=pl.col("target").sum().over("item_id")).with_columns(
    loo_n=pl.col("n_it") - 1, loo_t=pl.col("t_it") - pl.col("target")).with_columns(
    loo_ctr=(pl.col("loo_t") + 0.0158 * 5) / (pl.col("loo_n") + 5))
p(f"  val: кандидатов, чьё объявление есть в других лентах val: {(loo['loo_n'] > 0).mean():.3f}; доля позитивов при loo_t>0 / loo_t=0 & loo_n>0: "
  f"{loo.filter(pl.col('loo_t') > 0)['target'].mean():.4f} / {loo.filter((pl.col('loo_t') == 0) & (pl.col('loo_n') > 0))['target'].mean():.4f}")

# ---------------- L5: векторы одного объявления в train и val
p("== L5. Совпадают ли векторы объявления в таблицах train и val")
vi = fv.filter(pl.col("item_id__embedding_idx") >= 0).select("item_id", pl.col("item_id__embedding_idx").alias("vidx")).unique()
tmap = pl.read_parquet(TRF[:32], columns=["item_id", "item_id__embedding_idx"]).explode(["item_id", "item_id__embedding_idx"]).unique()
tmap = tmap.filter(pl.col("item_id__embedding_idx") >= 0).rename({"item_id__embedding_idx": "tidx"})
both = vi.join(tmap, on="item_id").sample(n=min(50000, len(vi.join(tmap, on="item_id"))), seed=0)


def emb(split):
    meta = json.loads((DATA / split / "item_embeddings" / "data.meta").read_text())
    return np.memmap(DATA / split / "item_embeddings" / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


ev, et_ = emb("val"), emb("train")
a = ev[np.sort(both["vidx"].to_numpy())].astype(np.float32)
order = np.argsort(both["vidx"].to_numpy())
b = et_[both["tidx"].to_numpy()[order]].astype(np.float32)
eq = (a == b).all(1)
cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
p(f"  объявлений в обеих таблицах (выборка): {len(both)}; вектор в точности совпадает: {eq.mean():.4f}; cos: медиана={np.median(cos):.4f}, p5={np.quantile(cos, 0.05):.4f}")
