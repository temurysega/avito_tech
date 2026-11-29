"""Проверка: не теряет ли NDCG оценка из-за точности bf16 (ничьи в score при пессимистичном правиле метрики).

Один и тот же чекпойнт оценивается на val в трёх режимах:
  bf16      — как при обучении: весь forward под autocast bf16, голова тоже;
  fp32head  — ствол под autocast bf16, выходная голова в fp32;
  fp32      — весь forward без autocast.
Для каждого: NDCG (all/early/late), доля лент с ничьими среди оценок, средний разброс оценок внутри ленты, средний |score|.

    python -I src/check_precision.py --runs t_s0 t_s1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).parent))
from nn_data import load  # noqa: E402
from protocol import report  # noqa: E402
from ranker2 import RUNS, Ranker2, Store, keys, make_batches, prefetch  # noqa: E402


@torch.no_grad()
def scores(model, store, mode, batch=128, tokens=16000):
    dev = torch.device("cuda")
    model.eval()
    out = np.zeros(int(store.c_len_np.sum()), np.float64)
    c_off = np.r_[0, np.cumsum(store.c_len_np)]
    orig_head = model.head.forward
    if mode == "fp32head":
        def head_fp32(z):
            with torch.autocast("cuda", enabled=False):
                return orig_head(z.float())
        model.head.forward = head_fp32
    for ids, b in prefetch(store, make_batches(store, np.arange(store.n), batch, False, 0, tokens), dev):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode != "fp32"):
            s, _ = model(b)
        m = b["c_mask"].cpu().numpy()
        cl = store.c_len_np[ids]
        dst = np.repeat(c_off[ids], cl) + (np.arange(cl.sum()) - np.repeat(np.cumsum(cl) - cl, cl))
        out[dst] = s.double().cpu().numpy()[m]
    model.head.forward = orig_head
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--val", default="val_h256")
    a = ap.parse_args()
    V = load(a.val)
    kv = keys(V)
    fv, yv, tv = kv["feed_id"].to_numpy(), kv["target"].to_numpy(), kv["ts"].to_numpy()
    for run in a.runs:
        if (RUNS / run / "report.json").exists():
            args = json.loads((RUNS / run / "report.json").read_text(encoding="utf-8"))["args"]
        elif (RUNS / run / "args.json").exists():
            args = json.loads((RUNS / run / "args.json").read_text(encoding="utf-8"))
        else:  # ранние учителя t_s0/t_s1: стандартная архитектура + почти-дубликаты
            args = {"d": 192, "heads": 4, "blocks": 2, "hist_layers": 1, "topk": 16, "hist": 256, "drop": 0.1, "dup": True}
        store = Store(V, torch.device("cpu"), args["hist"], args.get("cx", False))
        n_cx = int(store.c_x.shape[1]) if store.c_x is not None else 0
        model = Ranker2(args["d"], args["heads"], args["blocks"], args["hist_layers"], args["topk"], args["hist"], args["drop"],
                        dup=args.get("dup", False), n_cx=n_cx, pal=args.get("pal", False)).cuda()
        model.load_state_dict(torch.load(RUNS / run / "model.pt", weights_only=True, map_location="cuda"))
        for mode in ("bf16", "fp32head", "fp32"):
            s = scores(model, store, mode)
            df = pl.DataFrame({"f": fv, "s": s})
            g = df.group_by("f").agg(ties=pl.col("s").n_unique() < pl.len(), sd=pl.col("s").std(), am=pl.col("s").abs().mean())
            rep = report(fv, yv, s, tv)
            print(f"{run:<10} {mode:<9} all={rep['all']:.5f} early={rep['early']:.5f} late={rep['late']:.5f} | "
                  f"лент с ничьими={g['ties'].mean():.3f} разброс внутри ленты={g['sd'].mean():.3f} |score|={g['am'].mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
