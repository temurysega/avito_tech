#!/usr/bin/env bash
# Одна модель ранкера v2 на всём train. Использование: bash cloud/train_full.sh <имя_run> <seed> [доп. аргументы ranker2]
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate
NAME="${1:?имя run}"; SEED="${2:-0}"; shift 2 || true
python -I src/ranker2.py --name "$NAME" --seed "$SEED" --train train_h256 --val val_h256 --test test_h256 \
  --data-device cuda --batch 128 --tokens 16000 --epochs 10 --evals 10 "$@" 2>&1 | grep -v -i warn
