"""Предсказания на test и финальный бленд.

    python -I src/predict.py run tr64_all_binary_pos            # -> runs/<name>/test_pred.parquet
    python -I src/predict.py valfull valfull_all --rounds 200   # модель на всём val (для бленда)
    python -I src/predict.py blend sub_v1 run1 run2 ...         # z-score бленд -> submissions/sub_v1.parquet
"""
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from train_lgb import FEAT, RUNS, ROOT, feature_list, group_sizes, load, to_xy  # noqa: E402


def predict_run(name):
    r = json.loads((RUNS / name / "report.json").read_text(encoding="utf-8"))
    a = r["args"]
    m = lgb.Booster(model_str=(RUNS / name / "model.txt").read_text(encoding="utf-8"))
    te = load("test", extra=a.get("extra", []))
    X = to_xy(te, r["features"], a["use_pos"], a["pos_value"])
    p = m.predict(X)
    te.select("feed_id", "item_id").with_columns(pred=pl.Series(p)).write_parquet(RUNS / name / "test_pred.parquet")
    print(name, "test rows", len(p))


def val_full(name, rounds, lr=0.03, leaves=31, min_leaf=100):
    val, te = load("val"), load("test")
    feats = feature_list(val, "all")
    prm = {"objective": "lambdarank", "learning_rate": lr, "num_leaves": leaves, "min_data_in_leaf": min_leaf,
           "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "num_threads": 22,
           "verbose": -1, "seed": 0}
    preds = []
    for seed in range(3):  # несколько сидов — меньше дисперсия на маленьком val
        prm["seed"] = seed
        d = lgb.Dataset(to_xy(val, feats, False), val["target"].to_numpy(), group=group_sizes(val["feed_id"].to_numpy()),
                        feature_name=feats, categorical_feature=["category_id"])
        m = lgb.train(prm, d, rounds)
        preds.append(m.predict(to_xy(te, feats, False)))
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    te.select("feed_id", "item_id").with_columns(pred=pl.Series(np.mean(preds, 0))).write_parquet(out / "test_pred.parquet")
    print(name, "done")


def blend(sub_name, runs, weights=None):
    weights = weights or [1.0] * len(runs)
    ref = pl.read_parquet(ROOT / "sample_submission.parquet").select("feed_id", "item_id")
    df = ref
    for r in runs:
        df = df.join(pl.read_parquet(RUNS / r / "test_pred.parquet").rename({"pred": r}), on=["feed_id", "item_id"], how="left", maintain_order="left")
    z = lambda c: (pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-9)
    # ничьи считаются пессимистично -> разбиваем их крошечным случайным шумом (в среднем это лучше худшего порядка)
    noise = pl.Series(np.random.default_rng(0).random(len(df)) * 1e-5)
    df = df.with_columns(score=(pl.sum_horizontal([z(r) * w for r, w in zip(runs, weights)]) + noise).cast(pl.Float32))
    out = ROOT / "submissions"
    out.mkdir(exist_ok=True)
    df.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score").write_parquet(out / f"{sub_name}.parquet")
    print("saved", out / f"{sub_name}.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "valfull", "blend"])
    ap.add_argument("name")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--weights", type=float, nargs="*")
    a = ap.parse_args()
    if a.mode == "run":
        predict_run(a.name)
    elif a.mode == "valfull":
        val_full(a.name, a.rounds)
    else:
        blend(a.name, a.runs, a.weights)
