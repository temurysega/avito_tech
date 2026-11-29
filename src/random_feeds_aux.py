"""Детектор лент со случайным порядком внутри train по aux-голове трансформера.

aux-голова учится предсказывать продовый порядок показа (цель exp(-pos/tau)), поэтому для ленты в продовом порядке
её скор сильно согласован с -pos, а для ленты в случайном порядке — нет: z = Spearman(aux, -pos) * sqrt(M-1) ~ N(0, 1).
Для сравнения то же для основной головы. Калибровка: позиции в 2% лент с M>=50 перемешиваются.

    python -I src/random_feeds_aux.py --run t2_s0 --feeds 150000 --out reports/random_feeds_aux.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).parent))
from nn_data import load  # noqa: E402
from ranker2 import RUNS, Ranker2, Store, make_batches, prefetch  # noqa: E402
from reeval import run_args  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
out = []


def p(path, *a):
    out.append(" ".join(str(x) for x in a))
    print(*a, flush=True)
    Path(path).write_text("\n".join(out), encoding="utf-8")


def spearman_z(df, score, pos):
    x = df.with_columns(a=pl.col(score).rank("average").over("f"), b=(-pl.col(pos)).rank("average").over("f"))
    g = x.group_by("f").agg(rho=pl.corr("a", "b"), M=pl.len(), ts=pl.col("ts").first())
    return g.with_columns(rho=pl.col("rho").fill_nan(0).fill_null(0)).with_columns(z=pl.col("rho") * (pl.col("M") - 1).sqrt())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="t2_s0")
    ap.add_argument("--ckpt", default="model.pt")
    ap.add_argument("--train", default="train_h256")
    ap.add_argument("--feeds", type=int, default=150000)
    ap.add_argument("--out", default="reports/random_feeds_aux.txt")
    a = ap.parse_args()
    args = run_args(a.run)
    T = load(a.train)
    store = Store(T, torch.device("cpu"), args["hist"], bool(args.get("cx", False)))
    n_cx = int(store.c_x.shape[1]) if store.c_x is not None else 0
    dev = torch.device("cuda")
    model = Ranker2(args["d"], args["heads"], args["blocks"], args["hist_layers"], args["topk"], args["hist"], args["drop"],
                    dup=args.get("dup", False), n_cx=n_cx, pal=args.get("pal", False)).to(dev)
    model.load_state_dict(torch.load(RUNS / a.run / a.ckpt, weights_only=True, map_location=dev))
    model.eval()
    idx = np.arange(0, store.n, max(1, store.n // a.feeds))[: a.feeds]
    F, S, A, P = [], [], [], []
    for ids, b in prefetch(store, make_batches(store, idx, 128, False, 0, 16000), dev):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, sa = model(b)
        m = b["c_mask"]
        F.append(np.repeat(ids, store.c_len_np[ids]))
        S.append(s[m].float().cpu().numpy())
        A.append(sa[m].float().cpu().numpy())
        P.append(b["c_pos"][m].float().cpu().numpy())
    f = np.concatenate(F)
    df = pl.DataFrame({"f": f, "ts": np.asarray(T["ts"])[f], "s": np.concatenate(S), "aux": np.concatenate(A), "pos": np.concatenate(P)})
    p(a.out, f"прогон {a.run}/{a.ckpt}: {len(idx)} лент train, {df.height} кандидатов")
    res = {}
    for head in ("aux", "s"):
        g = spearman_z(df, head, "pos")
        res[head] = g
        p(a.out, f"голова {head}:")
        for lo, hi in ((2, 20), (20, 50), (50, 100), (100, 200), (200, 10000)):
            q = g.filter((pl.col("M") >= lo) & (pl.col("M") < hi))
            if q.height == 0:
                continue
            z, r = q["z"].to_numpy(), q["rho"].to_numpy()
            p(a.out, f"  M в [{lo},{hi}): лент={q.height:>7} rho медиана={np.median(r):.3f} | z: p0.5={np.quantile(z, .005):.1f} p1={np.quantile(z, .01):.1f} "
              f"p5={np.quantile(z, .05):.1f} p50={np.median(z):.1f} | доля z<2={np.mean(z < 2):.4f} z<3={np.mean(z < 3):.4f}")
    # калибровка на aux: перемешанные позиции в 2% лент с M>=50
    g = res["aux"]
    big = g.filter(pl.col("M") >= 50)
    rng = np.random.default_rng(0)
    special = rng.choice(big["f"].to_numpy(), size=max(1, int(0.02 * big.height)), replace=False)
    d2 = df.filter(pl.col("f").is_in(special)).with_columns(u=pl.Series(rng.random(df.filter(pl.col("f").is_in(special)).height)))
    d2 = d2.with_columns(pos=pl.col("u").rank("ordinal").over("f").cast(pl.Float32))
    zs = spearman_z(d2, "aux", "pos")["z"].to_numpy()
    zr = big["z"].to_numpy()
    for thr in (2, 3, 5):
        p(a.out, f"калибровка M>=50, порог z<{thr}: перемешанные ловятся {np.mean(zs < thr):.3f}; настоящих лент ниже порога {np.mean(zr < thr):.4f} "
          f"(при 2% случайных ожидали бы >= {0.02 * np.mean(zs < thr):.4f})")
    h = big.with_columns(day=pl.col("ts") // 86400, low=pl.col("z") < 3).group_by("day").agg(n=pl.len(), low=pl.col("low").mean()).sort("day")
    p(a.out, "по дням (день: лент, доля z<3):", "; ".join(f"{r[0]}: {r[1]}, {r[2]:.4f}" for r in h.iter_rows()))
    g.with_columns(feed_id=pl.Series(np.asarray(T["feed_id"])[g["f"].to_numpy()])).write_parquet(ROOT / "reports" / "random_feeds_aux_z.parquet")


if __name__ == "__main__":
    main()
