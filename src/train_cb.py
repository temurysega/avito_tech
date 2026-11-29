"""CatBoost YetiRank на ручных признаках train (модель другого семейства для ансамбля с трансформерами).

Ранняя остановка — по val-early; late и pub30/priv70 — проверка. Пишет runs/<name>/{val,test}_pred.parquet.

    python -I src/train_cb.py --name cb_tr8 --stride 64 --iters 2000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool

sys.path.insert(0, str(Path(__file__).parent))
from protocol import report, split_masks  # noqa: E402
from train_lgb import feature_list, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--stride", type=int, default=64, help="части train с номером, кратным stride (64 → 8 частей)")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--loss", default="YetiRank")
    ap.add_argument("--threads", type=int, default=22)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    from runlog import snapshot
    snapshot(out, a)
    t0 = time.time()
    tr = load("train", stride=a.stride)
    va = load("val")
    feats = feature_list(tr, "all")
    cat = ["category_id"]
    print(f"train {tr.height} строк / {tr['feed_id'].n_unique()} лент, признаков {len(feats)} ({time.time() - t0:.0f}s)", flush=True)
    to_pool = lambda d, lab=True: Pool(d.select(feats).to_pandas(), label=d["target"].to_numpy() if lab else None,  # noqa: E731
                                       group_id=d["feed_id"].to_numpy(), cat_features=cat)
    tv = va["timestamp"].to_numpy()
    early = split_masks(tv)["early"]
    ve = va.filter(pl.Series(early))
    m = CatBoostRanker(loss_function=a.loss, iterations=a.iters, learning_rate=a.lr, depth=a.depth, thread_count=a.threads,
                       eval_metric="NDCG:top=1000;type=Exp", random_seed=0, od_type="Iter", od_wait=200, verbose=100,
                       allow_writing_files=False)  # путь с кириллицей CatBoost не открывает
    m.fit(to_pool(tr), eval_set=to_pool(ve), use_best_model=True)
    pv = m.predict(to_pool(va))
    rep = report(va["feed_id"].to_numpy(), va["target"].to_numpy(), pv, tv)
    print(f"val: {rep} (деревьев {m.get_best_iteration()}, {time.time() - t0:.0f}s)", flush=True)
    va.select("feed_id", "item_id").with_columns(pred=pl.Series(pv)).write_parquet(out / "val_pred.parquet")
    te = load("test")
    pt = m.predict(to_pool(te, lab=False))
    te.select("feed_id", "item_id").with_columns(pred=pl.Series(pt)).write_parquet(out / "test_pred.parquet")
    imp = sorted(zip(m.get_feature_importance(), feats), reverse=True)[:12]
    (out / "report.json").write_text(json.dumps({"args": vars(a), "best": rep, "best_iteration": m.get_best_iteration(),
                                                 "importance": [[c, round(float(g), 2)] for g, c in imp],
                                                 "minutes": round((time.time() - t0) / 60, 1)}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("готово", round((time.time() - t0) / 60, 1), "мин", flush=True)


if __name__ == "__main__":
    main()
