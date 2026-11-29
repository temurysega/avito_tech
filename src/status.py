"""Сводка оценок прогонов ранкера по train.log: для каждого прогона — траектория early/late по эпохам и лучший по early.

    python -I src/status.py 'w2_*' 't4_*' 't5_*'
"""
import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"


def main():
    pats = sys.argv[1:] or ["*"]
    dirs = sorted({d for pat in pats for d in RUNS.glob(pat) if (d / "train.log").exists()})
    for d in dirs:
        ev = []
        for line in (d / "train.log").read_text(encoding="utf-8", errors="replace").splitlines():
            i = line.find('{"all"')
            if i >= 0:
                try:
                    ev.append(json.loads(line[i:]))
                except json.JSONDecodeError:
                    pass
        if not ev:
            print(f"{d.name:<22} оценок ещё нет")
            continue
        b = max(ev, key=lambda r: r["early"])
        traj = " ".join(f"{r['epoch']:g}:{r['early']:.4f}/{r['late']:.4f}" for r in ev)
        done = "готов" if (d / "report.json").exists() else f"{ev[-1]['minutes']:.0f} мин"
        print(f"{d.name:<22} лучший ep{b['epoch']:g} early={b['early']:.5f} late={b['late']:.5f} all={b['all']:.5f} [{done}] | {traj}")


if __name__ == "__main__":
    main()
