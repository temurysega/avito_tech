#!/usr/bin/env bash
# Очередь вариантов ранкера по слотам на всех картах машины: вариант стартует на карте, где обучается меньше PER_GPU процессов.
#   (setsid nohup bash cloud/gpu_queue.sh <файл вариантов> <PER_GPU> <эпох> > logs_queue.txt 2>&1 < /dev/null &)
# Файл перечитывается перед каждым стартом — варианты можно дописывать. Пропускаются готовые (report.json) и уже взятые (.queued).
set -uo pipefail
cd "$(dirname "$0")/.."
FILE="$1"; PER_GPU="$2"; EPOCHS="$3"
NGPU=$(nvidia-smi -L | wc -l)
count_on() {  # сколько процессов ranker2 обучается на карте $1 (по CUDA_VISIBLE_DEVICES процесса)
  local n=0 p
  for p in $(pgrep -f "[r]anker2.py --name"); do
    tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx "CUDA_VISIBLE_DEVICES=$1" && n=$((n + 1))
  done
  echo "$n"
}
while true; do
  next=""
  while IFS= read -r line; do
    line="${line%$'\r'}"
    [[ -z "${line// }" || "$line" =~ ^[[:space:]]*# ]] && continue
    n="${line%%|*}"
    if [ -f "runs/$n/report.json" ] || [ -f "runs/$n/.queued" ]; then continue; fi
    next="$line"; break
  done < "$FILE"
  if [ -z "$next" ]; then echo "[$(date +%T)] очередь $FILE пуста"; break; fi
  gpu=""
  while [ -z "$gpu" ]; do
    for g in $(seq 0 $((NGPU - 1))); do
      if [ "$(count_on "$g")" -lt "$PER_GPU" ]; then gpu="$g"; break; fi
    done
    [ -z "$gpu" ] && sleep 60
  done
  n="${next%%|*}"
  mkdir -p "runs/$n" && touch "runs/$n/.queued"
  bash cloud/run_variant.sh "$gpu" "$EPOCHS" "$next" &
  sleep 120  # дать процессу подняться на карте, прежде чем снова считать слоты
done
wait
