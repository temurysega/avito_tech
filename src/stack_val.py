"""Стекер на val: LightGBM поверх скоров трансформера (+ компактный ранкер, LightGBM-основа) и ручных признаков.

Зачем: трансформер учится на train (продовый порядок показа), а val/test — случайный порядок; часть связей в train
перевёрнута (например, возраст объявления f4). Стекер, обученный на val (тот же порядок, что в test, и свежее по времени),
может исправить такие сдвиги. Все входные скоры — от моделей, обученных только на train (val для них честный).

Проверки:
  1) время: обучение на val-early (ранняя остановка на 20% пользователей early) → предсказание val-late,
     парное сравнение с одним трансформером на late;
  2) OOF по фолдам пользователей на всём val (фиксированное число деревьев) → all/early/late;
  3) модель на всём val → test.

    python -I src/stack_val.py --name stk_v1 --runs t2_s0 --extra-runs matched_full_v1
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
from compare import slice_diff, zscore  # noqa: E402
from protocol import paired, report, split_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DATA = ROOT / "data" / "competition"
DROP = {"feed_id", "item_id", "target", "timestamp"}


def read_pred(k, run, split):
    for fn in (f"{split}_pred_fp32.parquet", f"{split}_pred.parquet"):
        f = RUNS / run / fn
        if f.exists():
            s = k.select("feed_id", "item_id").join(pl.read_parquet(f), on=["feed_id", "item_id"], how="left", maintain_order="left")["pred"]
            assert s.null_count() == 0, (run, split)
            return s.to_numpy().astype(np.float64)
    raise FileNotFoundError(f"{run}: нет предсказаний для {split}")


def lgb_core(k, split):
    third = "valcv_all" if split == "val" else "valfull_all"
    z = lambda s: zscore(k, s)  # noqa: E731
    return z(z(read_pred(k, "tr64_all_binary_pos", split)) + z(read_pred(k, "tr64_all_xendcg", split)) + z(read_pred(k, third, split)))


def build(split, runs, extra_runs, use_core):
    k = pl.read_parquet(ROOT / f"features/{split}/*.parquet").sort(["feed_id", "item_id"])
    cols = {}
    for r in runs:
        s = read_pred(k, r, split)
        cols[f"{r}_z"] = zscore(k, s)
        cols[f"{r}_raw"] = s
        cols[f"{r}_rk"] = k.select("feed_id").with_columns(s=pl.Series(s)).select(
            pl.col("s").rank("average", descending=True).over("feed_id") / pl.len().over("feed_id"))["s"].to_numpy()
    for r in extra_runs:
        cols[f"{r}_z"] = zscore(k, read_pred(k, r, split))
    if use_core:
        cols["lgb_core_z"] = lgb_core(k, split)
    k = k.with_columns(**{c: pl.Series(v, dtype=pl.Float32) for c, v in cols.items()})
    return k, list(cols)


def group_sizes(f):
    _, c = np.unique(f, return_counts=True)  # f отсортирован по ленте
    return c


def params(a, threads):
    return {"objective": "lambdarank", "learning_rate": a.lr, "num_leaves": a.leaves, "min_data_in_leaf": a.min_leaf,
            "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "lambdarank_truncation_level": 30,
            "metric": "ndcg", "eval_at": [1000], "num_threads": threads, "verbose": -1, "seed": a.seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", nargs="+", default=["t2_s0"], help="трансформеры: z, сырой скор и ранг в ленте")
    ap.add_argument("--extra-runs", nargs="*", default=["matched_full_v1"], help="другие модели: только z")
    ap.add_argument("--no-core", action="store_true", help="без LightGBM-основы v1")
    ap.add_argument("--feats", default="all", help="all — все ручные признаки; none — только скоры моделей")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--min-leaf", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=22)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # консоль Windows (cp1251) не печатает стрелки и минусы
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    from runlog import snapshot
    snapshot(out, a)
    t0 = time.time()
    v, sc = build("val", a.runs, a.extra_runs, not a.no_core)
    base_cols = [c for c in v.columns if c not in DROP and c not in sc and v[c].dtype.is_numeric()] if a.feats == "all" else []
    feats = base_cols + sc
    cat = ["category_id"] if "category_id" in feats else []
    X = v.select(feats).to_numpy().astype(np.float32)
    fv, yv, tv = v["feed_id"].to_numpy(), v["target"].to_numpy(), v["timestamp"].to_numpy()
    users = v.select("feed_id").join(pl.read_parquet(sorted((DATA / "val" / "impressions").glob("*.parquet")), columns=["feed_id", "user_id"]),
                                     on="feed_id", how="left", maintain_order="left")["user_id"].to_numpy().astype(np.int64)
    ukey = np.where(users > 0, users, -fv.astype(np.int64))  # анонимные — каждая лента сама по себе
    fold = (ukey * 2654435761 % 2 ** 32) % a.folds
    early = split_masks(tv)["early"]
    ref = v[f"{a.runs[0]}_z"].to_numpy().astype(np.float64)
    rep = {"feats": len(feats), "stack": sc}
    log = []

    def say(*x):
        s = " ".join(str(t) for t in x)
        log.append(s)
        print(s, flush=True)
        (out / "train.log").write_text("\n".join(log), encoding="utf-8")

    say(f"признаков {len(feats)} (ручных {len(base_cols)}), скоры: {sc}")
    # 1) время: early -> late
    es_m = early & (fold == 0)
    tr_m = early & (fold != 0)
    d1 = lgb.Dataset(X[tr_m], yv[tr_m], group=group_sizes(fv[tr_m]), feature_name=feats, categorical_feature=cat, free_raw_data=False)
    d2 = lgb.Dataset(X[es_m], yv[es_m], group=group_sizes(fv[es_m]), reference=d1)
    m = lgb.train(params(a, a.threads), d1, 5000, valid_sets=[d2], callbacks=[lgb.early_stopping(200, verbose=False)])
    n_rounds = max(int(m.best_iteration * 1.2), 50)
    dall = lgb.Dataset(X[early], yv[early], group=group_sizes(fv[early]), feature_name=feats, categorical_feature=cat)
    mf = lgb.train(params(a, a.threads), dall, n_rounds)
    p_late = np.zeros(len(v))
    p_late[~early] = mf.predict(X[~early])
    late = ~early
    from metric import ndcg
    rep["time_check"] = {"rounds": n_rounds, "late_stack": round(ndcg(fv[late], yv[late], p_late[late]), 5),
                         "late_ref": round(ndcg(fv[late], yv[late], ref[late]), 5),
                         "paired_late": paired(fv, yv, np.where(late, p_late, ref), ref, tv)}
    say(f"1) early→late: деревьев {n_rounds}; стекер {rep['time_check']['late_stack']} против {a.runs[0]} {rep['time_check']['late_ref']}; "
        f"парно {rep['time_check']['paired_late']}  ({time.time() - t0:.0f}s)")
    imp = sorted(zip(mf.feature_importance("gain"), feats), reverse=True)[:15]
    tot = sum(g for g, _ in zip(mf.feature_importance("gain"), feats))
    say("   важность (доля gain):", ", ".join(f"{c}={g / tot:.3f}" for g, c in imp))
    # 2) OOF по фолдам пользователей на всём val
    oof = np.zeros(len(v))
    for kf in range(a.folds):
        trm, tem = fold != kf, fold == kf
        dk = lgb.Dataset(X[trm], yv[trm], group=group_sizes(fv[trm]), feature_name=feats, categorical_feature=cat)
        oof[tem] = lgb.train(params(a, a.threads), dk, n_rounds).predict(X[tem])
    rep["oof"] = report(fv, yv, oof, tv)
    rep["oof_ref"] = report(fv, yv, ref, tv)
    rep["oof_paired_late"] = paired(fv, yv, oof, ref, tv)
    rep["oof_paired_early"] = paired(fv, yv, oof, ref, tv, part="early")
    say(f"2) OOF по пользователям: {rep['oof']}\n   {a.runs[0]}: {rep['oof_ref']}\n   парно late {rep['oof_paired_late']} early {rep['oof_paired_early']}")
    vv = v.select("feed_id", "item_id", "target", "timestamp", "M").join(
        pl.read_parquet(ROOT / "reports" / "val_new_items.parquet"), on="item_id", how="left", maintain_order="left")
    rep["slices_late"] = slice_diff(vv, oof, ref)
    say(f"   разрезы late (стекер − {a.runs[0]}): {rep['slices_late']}")
    v.select("feed_id", "item_id").with_columns(pred=pl.Series(oof)).write_parquet(out / "val_pred.parquet")
    # 3) весь val → test
    dfull = lgb.Dataset(X, yv, group=group_sizes(fv), feature_name=feats, categorical_feature=cat)
    mt = lgb.train(params(a, a.threads), dfull, int(n_rounds * 1.1))
    (out / "model.txt").write_text(mt.model_to_string(), encoding="utf-8")
    te, _ = build("test", a.runs, a.extra_runs, not a.no_core)
    pt = mt.predict(te.select(feats).to_numpy().astype(np.float32))
    te.select("feed_id", "item_id").with_columns(pred=pl.Series(pt)).write_parquet(out / "test_pred.parquet")
    rep["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "report.json").write_text(json.dumps({"args": vars(a), **rep}, indent=1, ensure_ascii=False), encoding="utf-8")
    say(f"3) test записан; {rep['minutes']} мин")


if __name__ == "__main__":
    main()
