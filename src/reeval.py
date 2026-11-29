"""Переоценка сохранённых чекпойнтов ранкера v2 текущим кодом (выходные головы в fp32) и предсказания по ним.

Зачем: до исправления голова считалась в bf16 — у 87% лент были ничьи в скорах, метрика (ничьи пессимистично)
занижалась, и выбор чекпойнта по early был испорчен. Здесь каждый model*.pt прогона оценивается заново.

    python -I src/reeval.py --runs t2_s0 t3_pal                 # NDCG каждого чекпойнта → runs/<run>/reeval.json
    python -I src/reeval.py --runs t2_s0 --write best           # + val/test скоры лучшего по early: *_fp32.parquet
    python -I src/reeval.py --runs t2_s0 --write all            # + val/test скоры каждого чекпойнта: preds/<ckpt>_{val,test}.npy
    python -I src/reeval.py --runs t2_s0 --write best --dump-train   # + логиты учителя на train (fp32)
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).parent))
from nn_data import load, with_cx  # noqa: E402
from protocol import report  # noqa: E402
from ranker2 import RUNS, build_model, Store, keys, predict  # noqa: E402

DEFAULT = {"d": 192, "heads": 4, "blocks": 2, "hist_layers": 1, "topk": 16, "hist": 256, "drop": 0.1, "dup": True}


def run_args(run):
    for f in ("report.json", "args.json"):
        p = RUNS / run / f
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            return j["args"] if f == "report.json" else j
    return dict(DEFAULT)  # ранние учителя t_s0/t_s1 без сохранённых аргументов


def ckpt_order(p):
    m = re.search(r"model_step(\d+)\.pt$", p.name)
    return (0, int(m.group(1))) if m else (1, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--val", default="val_h256")
    ap.add_argument("--test", default="test_h256")
    ap.add_argument("--train", default="train_h256")
    ap.add_argument("--write", choices=["none", "best", "all"], default="none")
    ap.add_argument("--only", nargs="*", default=None, help="оценить только эти файлы чекпойнтов (например model.pt model_step58560.pt)")
    ap.add_argument("--every", type=int, default=0, help=">0: из model_step*.pt брать каждый N-й (плюс последний и model.pt)")
    ap.add_argument("--dump-train", action="store_true")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tokens", type=int, default=16000)
    a = ap.parse_args()
    dev = torch.device("cuda")
    amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    V = load(a.val)
    kv = keys(V)
    fv, yv, tv = kv["feed_id"].to_numpy(), kv["target"].to_numpy(), kv["ts"].to_numpy()
    Te = load(a.test) if a.write != "none" else None
    for run in a.runs:
        args = run_args(run)
        cx, cxf, ext, cols = bool(args.get("cx", False)), args.get("cx_file"), args.get("extra_c"), args.get("cx_cols")
        vstore = Store(with_cx(V, a.val, cxf, False, ext, cols), torch.device("cpu"), args["hist"], cx)
        n_cx = int(vstore.c_x.shape[1]) if vstore.c_x is not None else 0
        model = build_model(args, n_cx).to(dev)
        cks = sorted((RUNS / run).glob("model*.pt"), key=ckpt_order)
        if a.only:
            cks = [c for c in cks if c.name in a.only]
        if a.every > 0:
            steps = [c for c in cks if c.name.startswith("model_step")]
            keep = set(steps[a.every - 1::a.every]) | set(steps[-1:]) | {c for c in cks if c.name == "model.pt"}
            cks = [c for c in cks if c in keep]
        res, best = [], None
        pdir = RUNS / run / "preds"
        tstore = Store(with_cx(Te, a.test, cxf, False, ext, cols), torch.device("cpu"), args["hist"], cx) if Te is not None else None
        for ck in cks:
            t0 = time.time()
            model.load_state_dict(torch.load(ck, weights_only=True, map_location=dev))
            pv = predict(model, vstore, dev, amp, a.batch, a.tokens)
            rep = report(fv, yv, pv, tv)
            ties = pl.DataFrame({"f": fv, "s": pv}).group_by("f").agg(t=pl.col("s").n_unique() < pl.len())["t"].mean()
            rep.update(ckpt=ck.name, ties=round(float(ties), 4))
            res.append(rep)
            print(f"{run:<14} {ck.name:<22} all={rep['all']:.5f} early={rep['early']:.5f} late={rep['late']:.5f} "
                  f"pub30={rep['pub30']:.5f} priv70={rep['priv70']:.5f} ties={rep['ties']:.3f} ({time.time() - t0:.0f}s)", flush=True)
            if a.write == "all":
                pdir.mkdir(exist_ok=True)
                np.save(pdir / f"{ck.stem}_val.npy", pv.astype(np.float32))
                np.save(pdir / f"{ck.stem}_test.npy", predict(model, tstore, dev, amp, a.batch, a.tokens).astype(np.float32))
            if best is None or rep["early"] > best[0]["early"]:
                best = (rep, pv)
        if not res:
            print(f"{run}: нет чекпойнтов")
            continue
        (RUNS / run / "reeval.json").write_text(json.dumps({"best": best[0], "all": res}, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{run:<14} ЛУЧШИЙ по early: {best[0]['ckpt']} early={best[0]['early']:.5f} late={best[0]['late']:.5f}", flush=True)
        if a.write != "none" or a.dump_train:
            model.load_state_dict(torch.load(RUNS / run / best[0]["ckpt"], weights_only=True, map_location=dev))
            if a.write != "none":
                kv.select("feed_id", "item_id").with_columns(pred=pl.Series(best[1])).write_parquet(RUNS / run / "val_pred_fp32.parquet")
                pt = predict(model, tstore, dev, amp, a.batch, a.tokens)
                keys(Te).select("feed_id", "item_id").with_columns(pred=pl.Series(pt)).write_parquet(RUNS / run / "test_pred_fp32.parquet")
            if a.dump_train:
                Tr = load(a.train, cx_file=cxf, extra=ext, cx_cols=cols)
                tl = predict(model, Store(Tr, torch.device("cpu"), args["hist"], cx), dev, amp, a.batch, a.tokens)
                np.save(RUNS / run / "train_logits.npy", tl.astype(np.float32))
                del Tr
            print(f"{run:<14} предсказания записаны ({best[0]['ckpt']})", flush=True)


if __name__ == "__main__":
    main()
