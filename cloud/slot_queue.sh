#!/usr/bin/env bash
# Очередь вариантов по слотам: новый вариант стартует, как только на машине обучается меньше MAX процессов ranker2.
#   bash cloud/slot_queue.sh <файл вариантов> <MAX> <эпох> [GPU=0]
# Файл перечитывается перед каждым стартом — варианты можно дописывать в конец, пока очередь работает.
# Строка: "имя|аргументы ranker2"; # и пустые строки пропускаются; готовые (report.json) и уже начатые (train.log) — тоже.
set -uo pipefail
cd "$(dirname "$0")/.."
FILE="$1"; MAX="$2"; EPOCHS="$3"; GPU="${4:-0}"
while true; do
  next=""
  while IFS= read -r line; do
    line="${line%$'\r'}"
    [[ -z "${line// }" || "$line" =~ ^[[:space:]]*# ]] && continue
    n="${line%%|*}"
    [ -f "runs/$n/report.json" ] || [ -f "runs/$n/train.log" ] && continue
    next="$line"; break
  done < "$FILE"
  if [ -z "$next" ]; then echo "[$(date +%T)] очередь $FILE пуста"; break; fi
  while [ "$(pgrep -fc '[r]anker2.py --name')" -ge "$MAX" ]; do sleep 60; done
  bash cloud/run_variant.sh "$GPU" "$EPOCHS" "$next" &
  sleep 90  # дать варианту создать train.log, чтобы не стартовать его повторно
done
wait
