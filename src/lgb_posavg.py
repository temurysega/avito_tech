"""Предсказания LightGBM с усреднением по значению pos (без выбора pos по валидации).

    python -I src/lgb_posavg.py p2_tr64_binary_pos      # -> runs/p2_tr64_binary_pos_pa/{val_pred,test_pred}.parquet

score = сумма z-score (внутри ленты) предсказаний при pos ∈ {0, 5, 10, 20}.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from protocol import report  # noqa: E402
from train_lgb import RUNS, load, to_xy  # noqa: E402

POS = (0, 5, 10, 20)


def zsum(df, preds):
    tmp = df.select("feed_id").with_columns([pl.Series(f"p{i}", p) for i, p in enumerate(preds)])
    z = [(pl.col(f"p{i}") - pl.col(f"p{i}").mean().over("feed_id")) / (pl.col(f"p{i}").std().over("feed_id") + 1e-9) for i in range(len(preds))]
    return tmp.select(pl.sum_horizontal(z).alias("s"))["s"].to_numpy()


def main(name):
    rep = json.loads((RUNS / name / "report.json").read_text(encoding="utf-8"))
    extra = rep["args"].get("extra", [])
    m = lgb.Booster(model_str=(RUNS / name / "model.txt").read_text(encoding="utf-8"))
    out = RUNS / f"{name}_pa"
    out.mkdir(exist_ok=True)
    res = {"source": name, "pos_values": POS}
    for split in ("val", "test"):
        d = load(split, extra=extra)
        s = zsum(d, [m.predict(to_xy(d, rep["features"], True, pv)) for pv in POS])
        d.select("feed_id", "item_id").with_columns(pred=pl.Series(s)).write_parquet(out / f"{split}_pred.parquet")
        if split == "val":
            res["proto"] = report(d["feed_id"].to_numpy(), d["target"].to_numpy(), s, d["timestamp"].to_numpy())
    (out / "report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(name, res["proto"])


if __name__ == "__main__":
    main(sys.argv[1])
