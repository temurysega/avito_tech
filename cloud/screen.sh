#!/usr/bin/env bash
# Волна скрининга вариантов ранкера v2: bash cloud/screen.sh <файл вариантов> [процессов на GPU=2] [эпох=3]
# В файле вариантов строка = "имя|аргументы ranker2"; пустые строки и строки с # пропускаются.
# Все варианты: весь train, одинаковый бюджет эпох и сид — сравнение парное по лентам val (src/wave_report.py).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate
FILE="${1:?файл вариантов}"; PER_GPU="${2:-2}"; EPOCHS="${3:-3}"
NGPU=$(nvidia-smi -L | wc -l); SLOTS=$((NGPU * PER_GPU))
i=0
while IFS='|' read -r name args || [ -n "$name" ]; do
  case "$name" in ""|\#*) continue ;; esac
  gpu=$((i % NGPU))
  CUDA_VISIBLE_DEVICES=$gpu nohup python -I src/ranker2.py --name "$name" --seed 0 --train train_h256 --val val_h256 --test test_h256 \
    --data-device cuda --batch 128 --tokens 16000 --epochs "$EPOCHS" --evals 3 $args > "logs_$name.txt" 2>&1 &
  echo "started $name on GPU $gpu: $args"
  i=$((i + 1))
  if [ $((i % SLOTS)) -eq 0 ]; then wait; fi
done < "$FILE"
wait
echo "wave done"
