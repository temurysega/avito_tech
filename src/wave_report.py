"""Сводка волны скрининга: каждый вариант парно против эталона на ранней и поздней части val.

    python -I src/wave_report.py w1_base w1_cx w1_ema ... > reports/wave1.txt
Первый аргумент — эталон.
"""
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from nn_data import load  # noqa: E402
from protocol import paired, report  # noqa: E402
from ranker2 import keys  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs"
V = load("val_h256")
kv = keys(V).sort(["feed_id", "item_id"])
fv, yv, tv = kv["feed_id"].to_numpy(), kv["target"].to_numpy(), kv["ts"].to_numpy()


def pred(run):
    return kv.select("feed_id", "item_id").join(pl.read_parquet(RUNS / run / "val_pred.parquet"), on=["feed_id", "item_id"],
                                                how="left", maintain_order="left")["pred"].to_numpy()


runs = sys.argv[1:]
ref = pred(runs[0])
print(f"{'вариант':<16} {'all':>8} {'early':>8} {'late':>8}   к эталону: early ± SE | late [95% CI]")
for r in runs:
    if not (RUNS / r / "val_pred.parquet").exists():
        print(f"{r:<16} нет результата")
        continue
    s = pred(r)
    rep = report(fv, yv, s, tv)
    pe, pl_ = paired(fv, yv, s, ref, tv, part="early"), paired(fv, yv, s, ref, tv, part="late")
    ep = json.loads((RUNS / r / "report.json").read_text(encoding="utf-8"))["best"]["epoch"] if (RUNS / r / "report.json").exists() else "?"
    print(f"{r:<16} {rep['all']:8.5f} {rep['early']:8.5f} {rep['late']:8.5f}   {pe['diff']:+.5f} ± {pe['se']:.5f} | "
          f"{pl_['diff']:+.5f} [{pl_['ci95'][0]:+.5f}; {pl_['ci95'][1]:+.5f}]  (эпоха {ep})")
