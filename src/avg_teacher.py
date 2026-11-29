"""Учитель для дистилляции: среднее логитов нескольких моделей на всём train.

Логиты каждой модели сначала стандартизуются внутри ленты (z-score), чтобы модели с разным масштабом весили одинаково.

    python -I src/avg_teacher.py teacher_A r2_full_s0 r2_full_s1 r2_full_s2 --train train_h256
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from nn_data import CACHE  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs"


def zscore_by_feed(x, c_off):
    sizes = np.diff(c_off)
    fid = np.repeat(np.arange(len(sizes)), sizes)
    s = np.bincount(fid, x, len(sizes))
    s2 = np.bincount(fid, x * x, len(sizes))
    mean = s / np.maximum(sizes, 1)
    std = np.sqrt(np.maximum(s2 / np.maximum(sizes, 1) - mean ** 2, 0)) + 1e-6
    return (x - mean[fid]) / std[fid]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--train", default="train_h256")
    a = ap.parse_args()
    c_off = np.load(CACHE / a.train / "c_off.npy")
    acc, stds = None, []
    sizes = np.diff(c_off)
    fid = np.repeat(np.arange(len(sizes)), sizes)
    for r in a.runs:
        raw = np.load(RUNS / r / "train_logits.npy").astype(np.float32)
        m = np.bincount(fid, raw, len(sizes)) / np.maximum(sizes, 1)
        stds.append(float(np.sqrt(np.bincount(fid, (raw - m[fid]) ** 2, len(sizes)) / np.maximum(sizes, 1)).mean()))
        x = zscore_by_feed(raw, c_off)
        acc = x if acc is None else acc + x
        print("added", r, "mean within-feed std of logits", round(stds[-1], 3), flush=True)
    acc = acc / len(a.runs) * float(np.mean(stds))  # возвращаем типичный масштаб логитов, чтобы softmax учителя не был слишком плоским
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    # масштаб: средний z-score; температура подбирается в лоссе ученика через softmax этих значений
    np.save(out / "train_logits.npy", acc.astype(np.float16))
    print("saved", out / "train_logits.npy")


if __name__ == "__main__":
    main()
