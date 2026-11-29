"""Проба «свежие данные со случайным показом в обучении» (урок RecSys Challenge 2024: дообучение на свежей неделе дало большой прирост).

Две модели LightGBM (binary + pos) на 16 частях train, одинаковое число деревьев (без ранней остановки):
  base  — только train;
  fresh — train + ленты val-early (22.09, случайный показ) с весом W; у них pos неизвестен -> NaN.
Проверка на val-late (24.09). Инференс: (а) усреднение по pos ∈ {0,5,10,20}; (б) pos = NaN («случайный показ», как у val/test).

    python -I src/fresh_probe.py reports/fresh_probe.txt
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from protocol import paired, report, split_masks  # noqa: E402
from train_lgb import feature_list, load  # noqa: E402

out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))
    Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")


ROUNDS, W_LIST = 600, (3.0, 10.0)
PRM = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.8,
       "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "num_threads": 20, "verbose": -1, "seed": 0, "max_bin": 255}

val = load("val")
tr = load("train", None, 32)
feats = feature_list(val, "all")
ts = val["timestamp"].to_numpy()
early = split_masks(ts)["early"]
fv, yv = val["feed_id"].to_numpy(), val["target"].to_numpy()


def X(df, pos):
    a = df.select(feats).to_numpy().astype(np.float32)
    if isinstance(pos, str) and pos == "col":
        pv = df["pos"].cast(pl.Float32).to_numpy() if "pos" in df.columns else np.full(len(df), np.nan, np.float32)
    else:
        pv = np.full(len(df), pos, np.float32)
    return np.hstack([a, pv[:, None]])


def zsum(preds):
    t = val.select("feed_id").with_columns([pl.Series(f"p{i}", q) for i, q in enumerate(preds)])
    z = [(pl.col(f"p{i}") - pl.col(f"p{i}").mean().over("feed_id")) / (pl.col(f"p{i}").std().over("feed_id") + 1e-9) for i in range(len(preds))]
    return t.select(pl.sum_horizontal(z).alias("s"))["s"].to_numpy()


def fit(df, w):
    d = lgb.Dataset(X(df, "col"), df["target"].to_numpy(), weight=w, feature_name=feats + ["pos"], categorical_feature=["category_id"])
    return lgb.train(PRM, d, ROUNDS)


def evaluate(m, name, ref=None):
    pa = zsum([m.predict(X(val, v)) for v in (0, 5, 10, 20)])
    pn = m.predict(X(val, np.nan))
    for lab, s in (("pos-avg", pa), ("pos=NaN", pn)):
        r = report(fv, yv, s, ts)
        line = f"{name:<24} {lab:<8} late={r['late']:.5f} (early={r['early']:.5f}{' — в обучении' if name != 'base' else ''})"
        if ref is not None:
            pr = paired(fv, yv, s, ref, ts)
            line += f"  к base(pos-avg) на late: {pr['diff']:+.5f} [{pr['ci95'][0]:+.5f}; {pr['ci95'][1]:+.5f}]"
        p(line)
    return pa


p(f"train строк={len(tr)}, val-early строк={int(early.sum())}, деревьев={ROUNDS}")
base = fit(tr, np.ones(len(tr), np.float32))
ref = evaluate(base, "base")
ve = val.filter(pl.Series(early)).drop("timestamp")
both = pl.concat([tr.drop("timestamp"), ve], how="diagonal_relaxed").sort(["feed_id", "item_id"])
is_val = both["pos"].is_null().to_numpy()
for W in W_LIST:
    m = fit(both, np.where(is_val, W, 1.0).astype(np.float32))
    evaluate(m, f"fresh (val-early x{W:g})", ref)
