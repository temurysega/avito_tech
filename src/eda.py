"""Первичный EDA: размеры, таргет, позиционный bias, признаки, утечки порядка."""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1] / "data" / "competition"
out = []


def p(*a):
    s = " ".join(str(x) for x in a)
    out.append(s)


def load(split, n_parts=None):
    files = sorted((ROOT / split / "impressions").glob("*.parquet"))
    if n_parts:
        files = files[:n_parts]
    return pl.read_parquet(files)


def auc(y, s):
    order = np.argsort(s, kind="mergesort")
    y = y[order]
    n1 = y.sum(); n0 = len(y) - n1
    ranks = np.arange(1, len(y) + 1)
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ndcg_groups(feed, y, s):
    """Среднее NDCG по лентам (полный, пессимистичные ничьи)."""
    df = pl.DataFrame({"f": feed, "y": y.astype(np.int8), "s": s.astype(np.float64)})
    df = df.sort(["f", "s", "y"], descending=[False, True, False])
    df = df.with_columns(r=pl.int_range(1, pl.len() + 1).over("f"))
    df = df.with_columns(d=1 / np.log2(pl.col("r") + 1))
    dcg = df.group_by("f").agg((pl.col("y") * pl.col("d")).sum().alias("dcg"), pl.col("y").sum().alias("np"))
    ideal = df.sort(["f", "y"], descending=[False, True]).with_columns(r=pl.int_range(1, pl.len() + 1).over("f"))
    ideal = ideal.with_columns(d=1 / np.log2(pl.col("r") + 1)).group_by("f").agg((pl.col("y") * pl.col("d")).sum().alias("idcg"))
    m = dcg.join(ideal, on="f")
    v = np.where(m["idcg"].to_numpy() > 0, m["dcg"].to_numpy() / np.maximum(m["idcg"].to_numpy(), 1e-12), 1.0)
    return v.mean()


val = load("val")
test = load("test")
tr = load("train", 8)  # ~50k лент для быстрых оценок

for name, d in [("train(8 parts)", tr), ("val", val), ("test", test)]:
    m = d["item_id"].list.len()
    h = d["history__item_id"].list.len()
    p(f"== {name}: feeds={len(d)} users={d['user_id'].n_unique()} cand_total={m.sum()}")
    p(f"   M: min={m.min()} p50={m.median()} mean={m.mean():.1f} p90={m.quantile(0.9)} max={m.max()}")
    p(f"   H: min={h.min()} p50={h.median()} mean={h.mean():.1f} zero_share={(h == 0).mean():.3f} full256={(h == 256).mean():.3f}")
    ts = d["timestamp"]
    p(f"   ts: {pl.from_epoch(pl.Series([ts.min(), ts.max()]), time_unit='s').to_list()}")
    if "target" in d.columns:
        pos = d["target"].list.sum()
        p(f"   positives/feed: mean={pos.mean():.2f} p50={pos.median()} max={pos.max()}  pos_rate={pos.sum() / m.sum():.4f}  feeds_with_0_pos={(pos == 0).mean():.3f}")
        p(f"   share feeds with exactly 1 pos={(pos == 1).mean():.3f}")
    ue = np.array(d["user_embedding"].head(2000).to_list(), dtype=np.float32)
    p(f"   user_emb: mean={ue.mean():.2f} std={ue.std():.2f} norm_mean={np.linalg.norm(ue, axis=1).mean():.1f} zeros={(np.abs(ue).sum(1) == 0).mean():.3f}")

# ---------- train: позиционный bias ----------
flat_tr = tr.select("feed_id", "pos", "target", "f1", "f2", "f3", "f4", "f5", "category_id", "item_id__embedding_idx", "item_id").explode(
    ["pos", "target", "f1", "f2", "f3", "f4", "f5", "category_id", "item_id__embedding_idx", "item_id"])
ctr = flat_tr.group_by((pl.col("pos") // 10) * 10).agg(pl.col("target").mean().alias("ctr"), pl.len().alias("n")).sort("pos")
p("\n== train CTR by pos bucket (10):")
p(ctr.head(31).to_pandas().to_string() if False else "\n".join(f"   pos {r[0]:>3}: ctr={r[1]:.4f} n={r[2]}" for r in ctr.head(31).iter_rows()))

# ---------- признаки: AUC в train и val ----------
flat_val = val.select("feed_id", "target", "f1", "f2", "f3", "f4", "f5", "category_id", "item_id__embedding_idx", "item_id").explode(
    ["target", "f1", "f2", "f3", "f4", "f5", "category_id", "item_id__embedding_idx", "item_id"])
p("\n== per-feature global AUC / per-feed NDCG (val) and AUC (train):")
rng = np.random.default_rng(0)
yv = flat_val["target"].to_numpy(); fv = flat_val["feed_id"].to_numpy()
p(f"   random NDCG val = {ndcg_groups(fv, yv, rng.random(len(yv))):.4f}")
for f in ["f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx", "item_id"]:
    sv = flat_val[f].to_numpy().astype(np.float64)
    st = flat_tr[f].to_numpy().astype(np.float64)
    a_v = auc(yv, sv); a_t = auc(flat_tr["target"].to_numpy(), st)
    n_plus = ndcg_groups(fv, yv, sv); n_minus = ndcg_groups(fv, yv, -sv)
    p(f"   {f:>24}: AUC val={a_v:.4f} train={a_t:.4f} | NDCG val (+)={n_plus:.4f} (-)={n_minus:.4f} | nunique={flat_val[f].n_unique()}")
p(f"   -pos as score in train: AUC={auc(flat_tr['target'].to_numpy(), -flat_tr['pos'].to_numpy().astype(float)):.4f}")
for f in ["f1", "f2", "f3", "f4", "f5"]:
    p(f"   corr(pos,{f}) train = {np.corrcoef(flat_tr['pos'].to_numpy(), flat_tr[f].to_numpy())[0, 1]:.3f};  {f} quantiles val: {np.quantile(flat_val[f].to_numpy(), [0, .1, .5, .9, 1]).round(3).tolist()} train: {np.quantile(flat_tr[f].to_numpy(), [0, .1, .5, .9, 1]).round(3).tolist()}")

# ---------- порядок индексов эмбеддингов: утечка исходной позиции? ----------
p("\n== embedding_idx vs pos (train): spearman per feed")
sp = []
for row in tr.head(3000).select("pos", "item_id__embedding_idx").iter_rows():
    pos_, idx_ = np.array(row[0]), np.array(row[1])
    ok = idx_ >= 0
    if ok.sum() > 5:
        a = np.argsort(np.argsort(pos_[ok])); b = np.argsort(np.argsort(idx_[ok]))
        sp.append(np.corrcoef(a, b)[0, 1])
p(f"   mean spearman={np.mean(sp):.3f}, share>0.99={np.mean(np.array(sp) > 0.99):.3f}")
# порядок строк в train-ленте относительно pos
mono = tr.head(3000).select(pl.col("pos").list.eval(pl.element().diff().drop_nulls() > 0).list.all()).to_series().mean()
p(f"   train rows sorted by pos within feed: share={mono:.3f}")

def idx_struct(d, name):
    r = d.select(pl.col("item_id__embedding_idx").list.eval(pl.element().filter(pl.element() >= 0)).alias("i"))
    rows = r["i"].to_list()
    contig = np.mean([len(x) > 0 and (max(x) - min(x) + 1 == len(x)) for x in rows])
    mins = np.array([min(x) if x else -1 for x in rows])
    p(f"   {name}: idx contiguous per feed share={contig:.3f}; feeds ordered by min idx vs file order spearman="
      f"{np.corrcoef(np.argsort(np.argsort(mins)), np.arange(len(mins)))[0, 1]:.3f}")
    hist = d.select(pl.col("history__item_id__embedding_idx").list.eval(pl.element().filter(pl.element() >= 0)).alias("h"))["h"].to_list()
    cand_max = np.array([max(x) if x else -1 for x in rows]); hist_min = np.array([min(x) if x else 10**12 for x in hist])
    p(f"   {name}: share feeds hist_min_idx > cand_max_idx = {np.mean(hist_min > cand_max):.3f}")

p("\n== embedding index structure")
idx_struct(tr.head(3000), "train")
idx_struct(val, "val")
idx_struct(test, "test")

# в val: связь target с рангом индекса внутри ленты
rk = val.select("feed_id", "target", "item_id__embedding_idx").explode(["target", "item_id__embedding_idx"]).with_columns(
    r=pl.col("item_id__embedding_idx").rank("ordinal").over("feed_id"), n=pl.len().over("feed_id"))
rk = rk.with_columns(q=(pl.col("r") - 1) / pl.col("n"))
p("   val target by relative rank of embedding_idx in feed (deciles):")
p("   " + str(rk.group_by((pl.col("q") * 10).floor()).agg(pl.col("target").mean()).sort("q")["target"].round(4).to_list()))
rk2 = val.select("feed_id", "target", "item_id").explode(["target", "item_id"]).with_columns(
    q=(pl.col("item_id").rank("ordinal").over("feed_id") - 1) / pl.len().over("feed_id"))
p("   val target by relative rank of item_id in feed (deciles):")
p("   " + str(rk2.group_by((pl.col("q") * 10).floor()).agg(pl.col("target").mean()).sort("q")["target"].round(4).to_list()))

# ---------- категории ----------
p("\n== category: val CTR top-10 categories by volume")
cat = flat_val.group_by("category_id").agg(pl.col("target").mean().alias("ctr"), pl.len().alias("n")).sort("n", descending=True)
p("   " + "; ".join(f"{r[0]}:{r[1]:.3f}({r[2]})" for r in cat.head(12).iter_rows()))

# ---------- история ----------
p("\n== history event_type / event_source distribution (val)")
h = val.select(pl.col("history__event_type").explode()).to_series().value_counts().sort("count", descending=True)
p("   event_type: " + "; ".join(f"{r[0]}:{r[1]}" for r in h.iter_rows()))
h = val.select(pl.col("history__event_source").explode()).to_series().value_counts().sort("count", descending=True)
p("   event_source: " + "; ".join(f"{r[0]}:{r[1]}" for r in h.head(15).iter_rows()))

# пересечение кандидатов с историей своей ленты
inter = val.select(pl.col("item_id").list.set_intersection("history__item_id").list.len()).to_series()
p(f"   val: share feeds where candidate item is in own history = {(inter > 0).mean():.4f}")
# категория кандидата в истории пользователя
cc = val.select("feed_id", "target", "category_id", "history__category_id").explode(["target", "category_id"])
cc = cc.with_columns(incat=pl.col("history__category_id").list.contains(pl.col("category_id")))
p("   val CTR if candidate category in history: " + str(cc.group_by("incat").agg(pl.col("target").mean(), pl.len()).sort("incat").rows()))

# ---------- пользователи ----------
p("\n== users overlap")
u_tr = set(load("train", 64)["user_id"].to_list())
for name, d in [("val", val), ("test", test)]:
    us = d["user_id"]
    p(f"   {name}: users={us.n_unique()}, feeds/user mean={len(d) / us.n_unique():.2f}, users with >1 feeds={(us.value_counts()['count'] > 1).mean():.3f}, in train(64 parts)={np.mean([u in u_tr for u in us.unique().to_list()]):.3f}")
p(f"   val∩test users = {len(set(val['user_id'].to_list()) & set(test['user_id'].to_list()))}")

# ---------- утечка из будущего: кандидат ленты A появляется в истории более поздней ленты B того же пользователя ----------
p("\n== future-history check (val): candidate appears in history of a LATER feed of same user")
v = val.select("feed_id", "user_id", "timestamp", "item_id", "target").explode(["item_id", "target"])
hh = val.select("user_id", pl.col("timestamp").alias("ts_b"), "history__item_id", "history__event_type").explode(["history__item_id", "history__event_type"]).rename({"history__item_id": "item_id"})
j = v.join(hh, on=["user_id", "item_id"], how="inner").filter(pl.col("ts_b") > pl.col("timestamp"))
j1 = j.group_by(["feed_id", "item_id"]).agg(pl.col("target").first(), pl.col("history__event_type").unique().alias("ev"))
p(f"   candidate rows found in later history: {len(j1)} of {len(v)}; target rate among them={j1['target'].mean() if len(j1) else 0:.3f} vs base {v['target'].mean():.4f}")
ev = j.group_by("history__event_type").agg(pl.col("target").mean().alias("ctr"), pl.len().alias("n")).sort("n", descending=True)
p("   by event_type: " + "; ".join(f"{r[0]}:{r[1]:.3f}({r[2]})" for r in ev.iter_rows()))

Path(sys.argv[1] if len(sys.argv) > 1 else "reports/eda.txt").write_text("\n".join(out), encoding="utf-8")
print("ok")
