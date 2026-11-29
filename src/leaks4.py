"""Утечка через пересчёт векторов объявлений: «подтянулся» ли вектор в таблице val к пользователю, который кликнул.

Для кандидатов val, у которых объявление есть и в таблице train (64 части):
  d = cos(user, v_val) - cos(user, v_train). Если таблицу val считали после периода с учётом взаимодействий,
  у позитивов d будет систематически больше, чем у негативов той же ленты.
Плюс: доля позитивов у объявлений, чей вектор изменился, и повторные позитивы пользователя из train.

    python -I src/leaks4.py reports/leaks4.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))
    Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")


def emb(split):
    meta = json.loads((DATA / split / "item_embeddings" / "data.meta").read_text())
    return np.memmap(DATA / split / "item_embeddings" / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


for split in ("val", "test"):
    d = pl.read_parquet(sorted((DATA / split / "impressions").glob("*.parquet")),
                        columns=["feed_id", "user_id", "item_id", "item_id__embedding_idx", "user_embedding"] + (["target"] if split == "val" else []))
    cols = ["item_id", "item_id__embedding_idx"] + (["target"] if split == "val" else [])
    f = d.select("feed_id", *cols).explode(cols).with_row_index("row")
    items = f["item_id"].unique()
    tmap = []
    for part in sorted((DATA / "train" / "impressions").glob("*.parquet"))[::8]:
        t = pl.read_parquet(part, columns=["item_id", "item_id__embedding_idx"]).explode(["item_id", "item_id__embedding_idx"])
        tmap.append(t.filter(pl.col("item_id").is_in(items.implode()) & (pl.col("item_id__embedding_idx") >= 0)).unique("item_id"))
    tmap = pl.concat(tmap).unique("item_id").rename({"item_id__embedding_idx": "tidx"})
    g = f.filter(pl.col("item_id__embedding_idx") >= 0).join(tmap, on="item_id")
    p(f"== {split}: кандидатов={len(f)}, с вектором и в train-таблице={len(g)} ({len(g) / len(f):.3f})")
    Ev, Et = emb(split), emb("train")
    vi, ti = g["item_id__embedding_idx"].to_numpy(), g["tidx"].to_numpy()
    o1, o2 = np.argsort(vi), np.argsort(ti)
    V = np.empty((len(g), 128), np.float32)
    V[o1] = Ev[vi[o1]]
    T = np.empty((len(g), 128), np.float32)
    T[o2] = Et[ti[o2]]
    users = np.asarray(d["user_embedding"].to_list(), dtype=np.float32)
    fid_to_row = {fid: k for k, fid in enumerate(d["feed_id"].to_list())}
    U = users[np.array([fid_to_row[x] for x in g["feed_id"].to_list()])]
    nu = np.linalg.norm(U, axis=1) + 1e-9
    cv = (U * V).sum(1) / nu / (np.linalg.norm(V, axis=1) + 1e-9)
    ct = (U * T).sum(1) / nu / (np.linalg.norm(T, axis=1) + 1e-9)
    changed = ~(V == T).all(1)
    g = g.with_columns(dcos=pl.Series(cv - ct), changed=pl.Series(changed), drift=pl.Series(1 - (V * T).sum(1) / (np.linalg.norm(V, axis=1) * np.linalg.norm(T, axis=1) + 1e-9)))
    p(f"  вектор изменился у {changed.mean():.3f} кандидатов; средний сдвиг (1-cos) среди изменившихся={g.filter(pl.col('changed'))['drift'].mean():.5f}")
    if split == "val":
        p(f"  доля позитивов: вектор изменился / не изменился = {g.filter(pl.col('changed'))['target'].mean():.4f} / {g.filter(~pl.col('changed'))['target'].mean():.4f}")
        gc = g.filter(pl.col("changed"))
        a = gc.group_by("target").agg(pl.col("dcos").mean().alias("mean"), pl.col("dcos").std().alias("std"), pl.len().alias("n")).sort("target")
        p("  d = cos(user, v_val) - cos(user, v_train) по target: " + str([tuple(round(x, 6) if isinstance(x, float) else x for x in r) for r in a.rows()]))
        # парно внутри лент: позитив против негативов той же ленты
        w = gc.group_by("feed_id").agg(pl.col("dcos").filter(pl.col("target") == 1).mean().alias("dp"),
                                       pl.col("dcos").filter(pl.col("target") == 0).mean().alias("dn")).drop_nulls()
        dd = (w["dp"] - w["dn"]).to_numpy()
        p(f"  внутри лент (позитив - негативы): {dd.mean():+.6f} ± {dd.std() / np.sqrt(len(dd)):.6f} (лент {len(dd)})")
        # ранговый тест dcos внутри ленты
        r = gc.with_columns(rk=pl.col("dcos").rank("average").over("feed_id"), M=pl.len().over("feed_id")).filter((pl.col("target") == 1) & (pl.col("M") > 1))
        u = ((r["rk"] - 0.5) / r["M"]).to_numpy()
        p(f"  mean u позитивов по рангу d внутри ленты={u.mean():.4f} (0.5 = нет связи, n={len(u)})")

# повторные позитивы: объявление было позитивом у этого же пользователя в train и снова кандидат в val
v = pl.read_parquet(sorted((DATA / "val" / "impressions").glob("*.parquet")), columns=["feed_id", "user_id", "item_id", "target"]).explode(["item_id", "target"])
past = pl.scan_parquet(sorted((DATA / "train" / "impressions").glob("*.parquet"))).filter(pl.col("user_id").is_in(v["user_id"].unique().implode())).select(
    "user_id", "item_id", "target").collect().explode(["item_id", "target"]).group_by("user_id", "item_id").agg(pl.col("target").max().alias("was_pos"), pl.len().alias("n_shown"))
x = v.join(past, on=["user_id", "item_id"], how="left")
p("== повторы из train у того же пользователя: доля позитивов в val при was_pos=1 / was_pos=0 / не показывался: "
  f"{x.filter(pl.col('was_pos') == 1)['target'].mean():.4f} ({x.filter(pl.col('was_pos') == 1).height}) / "
  f"{x.filter(pl.col('was_pos') == 0)['target'].mean():.4f} ({x.filter(pl.col('was_pos') == 0).height}) / {x.filter(pl.col('was_pos').is_null())['target'].mean():.4f}")
