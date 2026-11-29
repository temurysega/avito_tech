"""Парное сравнение run-ов и бленды по протоколу early/late.

    python -I src/compare.py --ref p2_tr64_binary_pos --runs nn_hist_pal nn_nohist_pal
    python -I src/compare.py --ref p2_tr64_binary_pos --blend p2_tr64_binary_pos nn_hist_pal

Срезы late: все ленты, ленты с одним позитивом, длинные ленты (M > 100),
ленты, где позитив — «новое» объявление (не встречалось в 64 частях train ни кандидатом, ни в истории).
Веса бленда подбираются только на early, на late — проверка.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from metric import ndcg_per_feed  # noqa: E402
from protocol import paired, report, split_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def base():
    v = pl.read_parquet(ROOT / "features/val/*.parquet", columns=["feed_id", "item_id", "target", "timestamp", "M"])
    cache = ROOT / "reports" / "val_new_items.parquet"
    if not cache.exists():  # какие объявления val не встречались в train (64 части)
        seen = set()
        for k in ("c_item",):
            seen.update(np.unique(np.load(ROOT / "nn_cache/train_s8" / f"{k}.npy")).tolist())
        tr = pl.scan_parquet(sorted((ROOT / "data/competition/train/impressions").glob("*.parquet"))[::8]).select(
            pl.col("history__item_id").explode()).unique().collect()["history__item_id"]
        seen.update(tr.to_list())
        items = v["item_id"].unique()
        pl.DataFrame({"item_id": items, "new": [i not in seen for i in items.to_list()]}).write_parquet(cache)
    v = v.join(pl.read_parquet(cache), on="item_id", how="left", maintain_order="left")
    return v.sort(["feed_id", "item_id"])


def load_pred(v, run):
    return v.select("feed_id", "item_id").join(pl.read_parquet(RUNS / run / "val_pred.parquet"), on=["feed_id", "item_id"], how="left", maintain_order="left")["pred"].to_numpy()


def zscore(v, s):
    return v.select(feed_id=pl.col("feed_id"), s=pl.Series(s)).select(
        (pl.col("s") - pl.col("s").mean().over("feed_id")) / (pl.col("s").std().over("feed_id") + 1e-9))["s"].to_numpy()


def slices(v):
    f = v.group_by("feed_id").agg(npos=pl.col("target").sum(), M=pl.col("M").first(),
                                  pos_new=(pl.col("new") & (pl.col("target") == 1)).sum()).sort("feed_id")
    return {"one_pos": f["npos"].to_numpy() == 1, "long_M>100": f["M"].to_numpy() > 100,
            "pos_is_new_item": (f["pos_new"] == f["npos"]).to_numpy()}


def slice_diff(v, s_new, s_ref):
    fv, yv, tv = v["feed_id"].to_numpy(), v["target"].to_numpy(), v["timestamp"].to_numpy()
    late = split_masks(tv)["late"]
    feeds, a = ndcg_per_feed(fv[late], yv[late], s_new[late])
    _, b = ndcg_per_feed(fv[late], yv[late], s_ref[late])
    sl = slices(v.filter(pl.Series(late)))
    out = {}
    for name, m in sl.items():
        d = (a - b)[m]
        out[name] = {"share": round(float(m.mean()), 3), "diff": round(float(d.mean()), 5), "se": round(float(d.std() / np.sqrt(max(len(d), 1))), 5)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--blend", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    v = base()
    fv, yv, tv = v["feed_id"].to_numpy(), v["target"].to_numpy(), v["timestamp"].to_numpy()
    ref = load_pred(v, a.ref)
    res = {"ref": a.ref, "ref_proto": report(fv, yv, ref, tv), "runs": {}, "blend": None}
    for r in a.runs:
        s = load_pred(v, r)
        res["runs"][r] = {"proto": report(fv, yv, s, tv), "paired_late_vs_ref": paired(fv, yv, s, ref, tv),
                          "slices_late_vs_ref": slice_diff(v, s, ref)}
    if a.blend:
        Z = [zscore(v, load_pred(v, r)) for r in a.blend]
        early = split_masks(tv)["early"]
        grid = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=len(Z)) if abs(sum(w) - 1) < 1e-6]
        from metric import ndcg
        best = max(grid, key=lambda w: ndcg(fv[early], yv[early], sum(wi * z for wi, z in zip(w, Z))[early]))
        s = sum(wi * z for wi, z in zip(best, Z))
        res["blend"] = {"runs": a.blend, "weights_fit_on_early": [round(float(x), 2) for x in best], "proto": report(fv, yv, s, tv),
                        "paired_late_vs_ref": paired(fv, yv, s, ref, tv), "slices_late_vs_ref": slice_diff(v, s, ref)}
    txt = json.dumps(res, indent=1, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
