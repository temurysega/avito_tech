"""Жадный ансамбль по early: на каждом шаге добавляем (с повторами) ту модель, что сильнее всего поднимает NDCG на early;
late — только для проверки. Скоры — z-score внутри ленты, усреднение с весами = числом выборов.

Источники скоров (в порядке ключей кэша val_h256 / test_h256):
  run:ckpt   — runs/<run>/preds/<ckpt>_{val,test}.npy (src/reeval.py --write all), например t4_s0:model_step58560
  run:best   — runs/<run>/{val,test}_pred_fp32.parquet или {val,test}_pred.parquet (ключи feed_id, item_id)

    python -I src/ens_greedy.py --name ens_v6 --items t4_s0:best t5_pal:best matched_full_v1:best --steps 12
Пишет submissions/sub_<name>.parquet и reports/<name>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from metric import ndcg  # noqa: E402
from nn_data import load  # noqa: E402
from protocol import paired, report, split_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def keyframe(split):
    D = load(f"{split}_h256", mmap=True)
    cl = np.diff(np.asarray(D["c_off"]))
    return pl.DataFrame({"feed_id": np.repeat(np.asarray(D["feed_id"]), cl), "item_id": np.asarray(D["c_item"]),
                         "ts": np.repeat(np.asarray(D["ts"]), cl), "target": np.asarray(D["c_y"])})


def zf(fid_idx, s, n_feeds):
    cnt = np.bincount(fid_idx, minlength=n_feeds).astype(np.float64)
    m = np.bincount(fid_idx, s, n_feeds) / np.maximum(cnt, 1)
    v = np.bincount(fid_idx, (s - m[fid_idx]) ** 2, n_feeds) / np.maximum(cnt, 1)
    return (s - m[fid_idx]) / (np.sqrt(v[fid_idx]) + 1e-9)


def source(k, item, split):
    run, ck = item.split(":")
    if ck == "best":
        for fn in (f"{split}_pred_fp32.parquet", f"{split}_pred.parquet"):
            f = RUNS / run / fn
            if f.exists():
                s = k.select("feed_id", "item_id").join(pl.read_parquet(f), on=["feed_id", "item_id"], how="left", maintain_order="left")["pred"]
                assert s.null_count() == 0, (item, split)
                return s.to_numpy().astype(np.float64)
        raise FileNotFoundError(item)
    x = np.load(RUNS / run / "preds" / f"{ck}_{split}.npy").astype(np.float64)
    assert len(x) == k.height, (item, split, len(x), k.height)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=12)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    kv, kt = keyframe("val"), keyframe("test")
    fv, yv, tv = kv["feed_id"].to_numpy(), kv["target"].to_numpy(), kv["ts"].to_numpy()
    fiv = np.unique(fv, return_inverse=True)[1]
    fit = np.unique(kt["feed_id"].to_numpy(), return_inverse=True)[1]
    early = split_masks(tv)["early"]
    V = {it: zf(fiv, source(kv, it, "val"), fiv.max() + 1) for it in a.items}
    single = {it: report(fv, yv, V[it], tv) for it in a.items}
    for it in a.items:
        print(f"{it:<36} {single[it]}")
    best1 = max(a.items, key=lambda it: single[it]["early"])
    # отбор Caruana с повторами: все шаги делаются (повтор модели = рост её веса), берётся префикс с лучшим early
    acc, chosen, hist = np.zeros(len(fv)), [], []
    for step in range(a.steps):
        cand = []
        for it in a.items:
            s = acc + V[it]
            cand.append((ndcg(fv[early], yv[early], s[early]), it))
        e, it = max(cand)
        acc += V[it]
        chosen.append(it)
        hist.append(e)
        print(f"шаг {step + 1}: +{it} early={e:.5f}", flush=True)
    k_best = int(np.argmax(hist)) + 1
    cnt = {}
    for it in chosen[:k_best]:
        cnt[it] = cnt.get(it, 0) + 1
    acc = sum(c * V[it] for it, c in cnt.items())
    rep = report(fv, yv, acc, tv)
    pr = paired(fv, yv, acc, V[best1], tv)
    print(f"ансамбль {cnt}: {rep}\n  late, ансамбль − лучший одиночный ({best1}): {pr}")
    st = sum(c * zf(fit, source(kt, it, "test"), fit.max() + 1) for it, c in cnt.items())
    noise = np.random.default_rng(0).random(len(st)) * 1e-6
    sub = kt.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)).with_columns(score=pl.Series(st + noise).cast(pl.Float32))
    dest = ROOT / "submissions" / f"sub_{a.name}.parquet"
    sub.write_parquet(dest)
    (ROOT / "reports" / f"{a.name}.json").write_text(json.dumps({"weights": cnt, "val": rep, "paired_late_vs_best": pr, "single": single,
                                                                  "early_path": hist}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"записан {dest.relative_to(ROOT)} ({sub.height} строк)")


if __name__ == "__main__":
    main()
