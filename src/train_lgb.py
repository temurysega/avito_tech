"""LightGBM LambdaRank: обучение на train-признаках, оценка на val.

Примеры:
    python -I src/train_lgb.py --name base --feats basic
    python -I src/train_lgb.py --name pos --feats all --use-pos
    python -I src/train_lgb.py --name valcv --feats all --val-cv 5
"""
import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from metric import all_ndcg  # noqa: E402
from protocol import report as proto_report, split_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "features"
RUNS = ROOT / "runs"
DROP = {"feed_id", "item_id", "target", "pos", "timestamp"}
BASIC = ["f1", "f2", "f3", "f4", "f5", "category_id", "u_dot", "u_cos", "emb_missing"]


def load(split, max_parts=None, stride=1, extra=()):
    files = sorted((FEAT / split).glob("*.parquet"))
    if stride > 1:  # part-номер кратен stride (part-00000, part-00032, ...)
        files = [f for f in files if int(f.stem.split("-")[1]) % stride == 0]
    files = files[:max_parts]
    if not extra:
        return pl.read_parquet(files).sort(["feed_id", "item_id"])
    parts = []
    for f in files:  # доп. признаки присоединяем по частям — так меньше пик памяти
        d = pl.read_parquet(f)
        for e in extra:
            d = d.join(pl.read_parquet(ROOT / e / split / f.name), on=["feed_id", "item_id"], how="left", maintain_order="left")
        parts.append(d)
    return pl.concat(parts).sort(["feed_id", "item_id"])


def feature_list(df, kind):
    if kind == "basic":
        return BASIC
    cols = [c for c in df.columns if c not in DROP]
    if kind == "all":
        return cols
    raise ValueError(kind)


def group_sizes(feed):
    _, counts = np.unique(feed, return_counts=True)  # feed отсортирован
    return counts


def to_xy(df, feats, use_pos, pos_value=None):
    X = df.select(feats).to_numpy().astype(np.float32)
    if use_pos:
        pos = df["pos"].to_numpy().astype(np.float32) if pos_value is None else np.full(len(df), pos_value, np.float32)
        X = np.hstack([X, pos[:, None]])
    return X


def params(a):
    return {
        "objective": a.objective, "learning_rate": a.lr, "num_leaves": a.leaves, "min_data_in_leaf": a.min_leaf,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0,
        "lambdarank_truncation_level": a.trunc, "metric": "ndcg", "eval_at": [1000], "num_threads": 22,  # eval_at=1000: полный NDCG (лент длиннее 300 нет)
        "verbose": -1, "seed": a.seed, "max_bin": 255,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--feats", default="all")
    ap.add_argument("--use-pos", action="store_true")
    ap.add_argument("--pos-value", type=float, default=0.0, help="значение pos на инференсе")
    ap.add_argument("--ulm", action="store_true", help="Unbiased LambdaMART: позиция передаётся в Dataset(position=...), не как признак")
    ap.add_argument("--max-parts", type=int, default=None)
    ap.add_argument("--train-stride", type=int, default=32, help="брать train part-файлы с номером, кратным stride")
    ap.add_argument("--neg-frac", type=float, default=1.0, help="доля негативов в train")
    ap.add_argument("--objective", default="lambdarank")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--min-leaf", type=int, default=200)
    ap.add_argument("--trunc", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--es", type=int, default=150, help="early stopping rounds")
    ap.add_argument("--val-cv", type=int, default=0, help=">0: обучаться только на val K-fold (in-distribution)")
    ap.add_argument("--predict-test", action="store_true")
    ap.add_argument("--stack", nargs="*", default=[], help="в режиме --val-cv: добавить val_pred.npy этих run-ов как признаки")
    ap.add_argument("--extra", nargs="*", default=[], help="папки с доп. признаками (например features_covis)")
    ap.add_argument("--val-early-train", action="store_true",
                    help="обучение только на val-early: число деревьев по внутреннему split по времени, OOF на early, проверка на late")
    a = ap.parse_args()
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    from runlog import snapshot
    snapshot(out, a)
    t0 = time.time()
    val = load("val", extra=a.extra)
    feats = feature_list(val, a.feats)
    yv, fv = val["target"].to_numpy(), val["feed_id"].to_numpy()
    report = {"args": vars(a), "features": feats}

    if a.val_early_train:
        tv = val["timestamp"].to_numpy()
        em = split_masks(tv)["early"]
        Xv = to_xy(val, feats, False)
        cat = ["category_id"] if "category_id" in feats else "auto"
        # 1) число деревьев: внутри early первые 70% по времени — обучение, последние 30% — остановка
        e_idx = np.flatnonzero(em)
        cut = np.quantile(tv[e_idx], 0.7)
        in_tr, in_va = em & (tv <= cut), em & (tv > cut)
        d1 = lgb.Dataset(Xv[in_tr], yv[in_tr], group=group_sizes(fv[in_tr]), feature_name=feats, categorical_feature=cat)
        d2 = lgb.Dataset(Xv[in_va], yv[in_va], group=group_sizes(fv[in_va]), reference=d1)
        m = lgb.train(params(a), d1, a.rounds, valid_sets=[d2], callbacks=[lgb.early_stopping(a.es, verbose=False)])
        n_rounds = max(int(m.best_iteration * 1.15), 20)  # чуть больше данных при дообучении
        report["rounds"] = n_rounds
        # 2) OOF на early с фиксированным числом деревьев (для подбора весов бленда на early)
        pv = np.zeros(len(val))
        folds = (np.unique(fv, return_inverse=True)[1] * 2654435761 % 2**32) % 5
        for k in range(5):
            trm, tem = em & (folds != k), em & (folds == k)
            dk = lgb.Dataset(Xv[trm], yv[trm], group=group_sizes(fv[trm]), feature_name=feats, categorical_feature=cat)
            pv[tem] = lgb.train(params(a), dk, n_rounds).predict(Xv[tem])
        # 3) модель на всём early -> late
        dall = lgb.Dataset(Xv[em], yv[em], group=group_sizes(fv[em]), feature_name=feats, categorical_feature=cat)
        mf = lgb.train(params(a), dall, n_rounds)
        pv[~em] = mf.predict(Xv[~em])
        (out / "model.txt").write_text(mf.model_to_string(), encoding="utf-8")
        report["val"] = all_ndcg(fv[~em], yv[~em], pv[~em])
        report["proto"] = proto_report(fv, yv, pv, tv)
        report["note"] = "early = OOF, late = модель на всём early"
        val.select("feed_id", "item_id").with_columns(pred=pl.Series(pv)).write_parquet(out / "val_pred.parquet")
    elif a.val_cv:
        # K-fold по лентам val: модель видит только «случайные» ленты
        folds = (np.unique(fv, return_inverse=True)[1] * 2654435761 % 2**32) % a.val_cv
        oof = np.zeros(len(val))
        Xv = to_xy(val, feats, False)
        for r in a.stack:
            sp = val.select("feed_id", "item_id").join(pl.read_parquet(RUNS / r / "val_pred.parquet"), on=["feed_id", "item_id"], how="left", maintain_order="left")
            Xv = np.hstack([Xv, sp["pred"].to_numpy()[:, None].astype(np.float32)])
        feats = feats + [f"stack_{r}" for r in a.stack]
        iters = []
        for k in range(a.val_cv):
            tr_m, te_m = folds != k, folds == k
            dtr = lgb.Dataset(Xv[tr_m], yv[tr_m], group=group_sizes(fv[tr_m]), feature_name=feats, categorical_feature=["category_id"])
            dte = lgb.Dataset(Xv[te_m], yv[te_m], group=group_sizes(fv[te_m]), reference=dtr)
            m = lgb.train(params(a), dtr, a.rounds, valid_sets=[dte], callbacks=[lgb.early_stopping(200, verbose=False)])
            oof[te_m] = m.predict(Xv[te_m], num_iteration=m.best_iteration)
            iters.append(m.best_iteration)
        report["val"] = all_ndcg(fv, yv, oof)
        report["iters"] = iters
        val.select("feed_id", "item_id").with_columns(pred=pl.Series(oof)).write_parquet(out / "val_pred.parquet")
    else:
        tr = load("train", a.max_parts, a.train_stride, a.extra)
        if a.neg_frac < 1:
            rng = np.random.default_rng(a.seed)
            keep = (tr["target"].to_numpy() == 1) | (rng.random(len(tr)) < a.neg_frac)
            tr = tr.filter(pl.Series(keep))
        report["train_rows"] = len(tr)
        report["train_feeds"] = tr["feed_id"].n_unique()
        names = feats + (["pos"] if a.use_pos else [])
        Xt = to_xy(tr, feats, a.use_pos)
        dtr = lgb.Dataset(Xt, tr["target"].to_numpy(), group=group_sizes(tr["feed_id"].to_numpy()), feature_name=names,
                          categorical_feature=["category_id"] if "category_id" in feats else "auto",
                          position=tr["pos"].to_numpy().astype(np.int32) if a.ulm else None)
        Xv = to_xy(val, feats, a.use_pos, a.pos_value)
        tv = val["timestamp"].to_numpy()
        em = split_masks(tv)["early"]
        dv = lgb.Dataset(Xv[em], yv[em], group=group_sizes(fv[em]), reference=dtr)  # остановка только по early
        del tr, Xt
        log = {}
        m = lgb.train(params(a), dtr, a.rounds, valid_sets=[dv], valid_names=["early"],
                      callbacks=[lgb.early_stopping(a.es, verbose=False), lgb.log_evaluation(100), lgb.record_evaluation(log)])
        report["best_iter"] = m.best_iteration
        if a.use_pos:  # значение pos на инференсе выбираем по early, late только смотрим
            by = {}
            for pvv in (0, 5, 10, 20, 50):
                p_ = m.predict(to_xy(val, feats, True, pvv), num_iteration=m.best_iteration)
                by[pvv] = proto_report(fv, yv, p_, tv)
            report["val_by_pos_value"] = {str(k): v for k, v in by.items()}
            a.pos_value = float(max(by, key=lambda k: by[k]["early"]))
            report["pos_value_chosen_on_early"] = a.pos_value
            Xv = to_xy(val, feats, True, a.pos_value)
        pv = m.predict(Xv, num_iteration=m.best_iteration)
        report["val"] = all_ndcg(fv, yv, pv)
        report["proto"] = proto_report(fv, yv, pv, tv)
        val.select("feed_id", "item_id").with_columns(pred=pl.Series(pv)).write_parquet(out / "val_pred.parquet")
        (out / "model.txt").write_text(m.model_to_string(num_iteration=m.best_iteration), encoding="utf-8")
        imp = sorted(zip(names, m.feature_importance("gain")), key=lambda x: -x[1])
        report["importance_gain_top"] = [(n, round(float(g), 1)) for n, g in imp[:40]]
        if a.predict_test:
            te = load("test", extra=a.extra)
            pt = m.predict(to_xy(te, feats, a.use_pos, a.pos_value), num_iteration=m.best_iteration)
            sub = te.select("feed_id", "item_id").with_columns(score=pl.Series(pt, dtype=pl.Float32))
            sub.write_parquet(out / "submission.parquet")
    report["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k in ("proto", "best_iter", "pos_value_chosen_on_early", "rounds", "minutes")}))


if __name__ == "__main__":
    main()
