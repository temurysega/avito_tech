"""Поиск утечек, часть 1 (val/test + 8 частей train, быстро).

L1 порядок кандидатов в массивах; L2 порядок строк sample_submission; L3/L4 индексы эмбеддингов и item_id;
L7 динамика f1..f5 одного объявления; L8 ленты одного пользователя.

Тест «нормированный ранг позитива»: для каждой ленты считаем u = (ранг - 0.5) / M позитивов по проверяемой величине.
Если величина не связана с target, среднее u = 0.5, а децили равны 0.1.

    python -I src/leaks1.py reports/leaks1.txt
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
F = ["f1", "f2", "f3", "f4", "f5"]
CAND = ["item_id", "item_id__embedding_idx", "category_id", *F]
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))
    print(" ".join(str(x) for x in a).encode("ascii", "replace").decode(), flush=True)


def read(split, cols, n=None):
    files = sorted((DATA / split / "impressions").glob("*.parquet"))[:n]
    return pl.read_parquet(files, columns=cols)


def flat(d):
    cols = [c for c in CAND + ["target", "pos"] if c in d.columns]
    f = d.select("feed_id", "timestamp", "user_id", *cols).explode(cols)
    return f.with_columns(idx=pl.int_range(pl.len()).over("feed_id"), M=pl.len().over("feed_id"))


def rank_test(f, expr, name):
    d = f.with_columns(_v=expr).with_columns(r=pl.col("_v").rank("average").over("feed_id"))
    pos = d.filter(pl.col("target") == 1).with_columns(u=(pl.col("r") - 0.5) / pl.col("M"))
    u = pos["u"].to_numpy()
    pf = pos.group_by("feed_id").agg(pl.col("u").mean())["u"].to_numpy()
    hist = np.histogram(u, bins=10, range=(0, 1))[0] / len(u)
    z = (pf.mean() - 0.5) / (pf.std() / np.sqrt(len(pf)))
    p(f"  {name:<34} mean u={u.mean():.4f}  per-feed={pf.mean():.4f}  z={z:+.2f}  deciles={np.round(hist, 3).tolist()}")


def spearman_by_feed(f, a, b):
    s = f.group_by("feed_id").agg(pl.corr(pl.col(a).cast(pl.Float64), pl.col(b).cast(pl.Float64), method="spearman").alias("c"))["c"]
    s = s.drop_nulls().drop_nans()
    return s.mean(), s.std()


val = read("val", ["feed_id", "timestamp", "user_id", *CAND, "target", "history__item_id", "history__event_type"])
test = read("test", ["feed_id", "timestamp", "user_id", *CAND, "history__item_id", "history__event_type"])
tr = read("train", ["feed_id", "timestamp", "user_id", *CAND, "target", "pos"], 8)
fv, ft, ftr = flat(val), flat(test), flat(tr)

# ---------------- L1
p("== L1. Порядок кандидатов в массивах")
rank_test(fv, pl.col("idx"), "val: индекс в массиве")
m, s = spearman_by_feed(ftr, "idx", "pos")
p(f"  train: spearman(индекс в массиве, pos) по лентам: mean={m:+.4f} std={s:.4f}")
for name, f in (("val", fv), ("test", ft)):
    for c in ("item_id", "item_id__embedding_idx", "f1", "category_id"):
        m, s = spearman_by_feed(f, "idx", c)
        p(f"  {name}: spearman(индекс, {c}) mean={m:+.4f}")
# одинаковая ли перестановка у лент одной длины: сравним «индекс позитива» у лент одинакового M
p("  val: доля позитивов в первой/последней пятой части массива: "
  f"{fv.filter(pl.col('target') == 1).select(((pl.col('idx') / pl.col('M')) < 0.2).mean()).item():.4f} / "
  f"{fv.filter(pl.col('target') == 1).select(((pl.col('idx') / pl.col('M')) >= 0.8).mean()).item():.4f} (ожидание 0.2 / 0.2 с поправкой на дискретность)")

# ---------------- L2
p("== L2. Порядок строк в sample_submission")
sub = pl.read_parquet(ROOT / "sample_submission.parquet")
t = ft.select("feed_id", "item_id")
same = len(sub) == len(t) and bool((sub["feed_id"] == t["feed_id"]).all()) and bool((sub["item_id"] == t["item_id"]).all())
p(f"  строки шаблона идут ровно в порядке массивов test: {same}")
s2 = sub.with_columns(sidx=pl.int_range(pl.len()).over("feed_id"))
j = ft.select("feed_id", "item_id", "idx", "f1", "item_id__embedding_idx").join(s2, on=["feed_id", "item_id"], how="inner")
for c in ("idx", "item_id", "f1", "item_id__embedding_idx"):
    m, _ = spearman_by_feed(j, "sidx", c)
    p(f"  spearman(порядок в шаблоне, {c}) mean={m:+.4f}")
feed_order = sub.select("feed_id").unique(maintain_order=True)["feed_id"].to_numpy()
p(f"  ленты в шаблоне отсортированы по feed_id: {bool((np.diff(feed_order) > 0).all())}")

# ---------------- L3/L4
p("== L3/L4. Индексы эмбеддингов и item_id")
rank_test(fv, pl.col("item_id__embedding_idx"), "val: ранг emb_idx")
rank_test(fv, pl.col("item_id"), "val: ранг item_id")
for name, f in (("val", fv), ("test", ft)):
    u = f.select("item_id", "item_id__embedding_idx").unique().filter(pl.col("item_id__embedding_idx") >= 0)
    sp = u.select(pl.corr("item_id", "item_id__embedding_idx", method="spearman")).item()
    p(f"  {name}: пар (item, idx)={len(u)}; item c >1 idx: {u['item_id'].is_duplicated().sum()}; idx c >1 item: "
      f"{u['item_id__embedding_idx'].is_duplicated().sum()}; spearman(item_id, idx) по объявлениям={sp:+.4f}")
# item_id как прокси возраста: первое появление объявления кандидатом в val+test
fs = pl.concat([fv.select("item_id", "timestamp"), ft.select("item_id", "timestamp")]).group_by("item_id").agg(pl.col("timestamp").min().alias("first"))
p(f"  spearman(item_id, первое появление кандидатом в val+test) = {fs.select(pl.corr('item_id', 'first', method='spearman')).item():+.4f}")
ftr_first = ftr.group_by("item_id").agg(pl.col("timestamp").min().alias("first"))
p(f"  spearman(item_id, первое появление в 8 частях train) = {ftr_first.select(pl.corr('item_id', 'first', method='spearman')).item():+.4f}")
q = fs.with_columns(b=pl.col("item_id").qcut(10, labels=[str(i) for i in range(10)])).group_by("b").agg(
    pl.col("first").median()).sort("b")
p("  медиана первого появления по децилям item_id (часы от начала val): " + str(((q["first"] - fs["first"].min()) / 3600).round(1).to_list()))

# ---------------- L7
p("== L7. f1..f5 одного и того же объявления в разных лентах (val)")
g = fv.group_by("item_id").agg(pl.len().alias("n"), pl.col("timestamp").n_unique().alias("nts"), pl.col("user_id").n_unique().alias("nu"),
                               *[pl.col(c).n_unique().alias(c + "_nu") for c in F], *[pl.col(c).std().alias(c + "_sd") for c in F]).filter(pl.col("n") >= 2)
p(f"  объявлений в >=2 лентах: {len(g)}")
for c in F:
    p(f"  {c}: доля объявлений с одинаковым значением во всех лентах={(g[c + '_nu'] == 1).mean():.3f}; "
      f"средний разброс внутри объявления={g[c + '_sd'].mean():.4f} при общем std={fv[c].std():.4f}")
g2 = fv.group_by("item_id", "timestamp").agg(pl.len().alias("n"), *[pl.col(c).n_unique().alias(c) for c in F]).filter(pl.col("n") >= 2)
p(f"  одно объявление в один момент у разных пользователей ({len(g2)} случаев): доля одинакового f1..f5 = "
  + str([round(float((g2[c] == 1).mean()), 3) for c in F]))
# изменение f во времени и исход: пары (раньше E, позже A) одного объявления в разных лентах
pairs = fv.select("item_id", "timestamp", "target", *F).sort("item_id", "timestamp").with_columns(
    [pl.col(c).shift(1).over("item_id").alias(c + "_prev") for c in F] + [pl.col("target").shift(1).over("item_id").alias("t_prev"),
                                                                          pl.col("timestamp").shift(1).over("item_id").alias("ts_prev")]
).filter(pl.col("t_prev").is_not_null() & (pl.col("timestamp") > pl.col("ts_prev")))
p(f"  пар (раньше, позже) одного объявления: {len(pairs)}")
for c in F:
    d = pairs.with_columns(dlt=pl.col(c) - pl.col(c + "_prev"))
    a1 = d.group_by("target").agg(pl.col("dlt").mean()).sort("target")["dlt"].to_list()
    a2 = d.group_by("t_prev").agg(pl.col("dlt").mean()).sort("t_prev")["dlt"].to_list()
    p(f"  {c}: прирост (позже - раньше) при target позже = 0/1: {np.round(a1, 4).tolist()}; при target раньше = 0/1: {np.round(a2, 4).tolist()}")

# ---------------- L8
p("== L8. Несколько лент одного пользователя")
for name, d in (("val", val), ("test", test)):
    uu = d.group_by("user_id").agg(pl.len().alias("nf")).filter(pl.col("nf") >= 2)
    p(f"  {name}: пользователей с >=2 лентами: {len(uu)}; их лент: {uu['nf'].sum()} из {len(d)}")
# в val: исчезновение кандидата из следующей ленты того же пользователя и попадание в её историю
vv = val.filter(pl.col("user_id").is_in(val.group_by("user_id").agg(pl.len().alias("nf")).filter(pl.col("nf") >= 2)["user_id"].implode()))
vv = vv.sort("user_id", "timestamp").with_columns(nxt_items=pl.col("item_id").shift(-1).over("user_id"),
                                                   nxt_hist=pl.col("history__item_id").shift(-1).over("user_id"),
                                                   nxt_ts=pl.col("timestamp").shift(-1).over("user_id")).filter(pl.col("nxt_items").is_not_null())
x = vv.select("feed_id", "item_id", "target", "nxt_items", "nxt_hist").explode(["item_id", "target"]).with_columns(
    in_next=pl.col("nxt_items").list.contains(pl.col("item_id")), in_next_hist=pl.col("nxt_hist").list.contains(pl.col("item_id")))
p(f"  val, пары лент одного пользователя: {vv.height}; кандидатов в первой ленте: {len(x)}")
p("  доля позитивов: остался в следующей ленте / исчез / попал в её историю: "
  f"{x.filter(pl.col('in_next'))['target'].mean():.4f} / {x.filter(~pl.col('in_next'))['target'].mean():.4f} / "
  f"{x.filter(pl.col('in_next_hist'))['target'].mean() if x['in_next_hist'].any() else float('nan'):.4f}")
p(f"  доля кандидатов, попавших в историю следующей ленты: {x['in_next_hist'].mean():.4f}; доля позитивов среди всех: {x['target'].mean():.4f}")

Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")
