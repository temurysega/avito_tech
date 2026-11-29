#!/usr/bin/env bash
# Очередь вариантов ранкера по слотам на всех картах машины: вариант стартует на карте, где свободно достаточно слотов.
#   (setsid nohup bash cloud/gpu_queue.sh <файл вариантов> <PER_GPU> <эпох> > logs_queue.txt 2>&1 < /dev/null &)
# Файл перечитывается перед каждым стартом — варианты можно дописывать. Пропускаются готовые (report.json) и уже взятые (.queued).
# Вариант с энкодером LLaMA 1.1B (--arch hllm) занимает 2 слота.
set -uo pipefail
cd "$(dirname "$0")/.."
FILE="$1"; PER_GPU="$2"; EPOCHS="$3"
NGPU=$(nvidia-smi -L | wc -l)
weight_of() {
  case "$1" in *"--arch hllm"*) echo 2 ;; *) echo 1 ;; esac
}
count_on() {  # занятые слоты на карте $1 (по CUDA_VISIBLE_DEVICES процесса)
  # без grep -q в конвейере: при pipefail ранний выход grep обрывал tr (SIGPIPE) и процесс случайно не засчитывался
  local n=0 p env cmd
  for p in $(pgrep -f "[r]anker2.py --name"); do
    env=$(tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null) || continue
    case $'\n'"$env"$'\n' in *$'\n'"CUDA_VISIBLE_DEVICES=$1"$'\n'*) ;; *) continue ;; esac
    cmd=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null) || continue
    n=$((n + $(weight_of "$cmd")))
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
  need=$(weight_of "$next")
  gpu=""
  while [ -z "$gpu" ]; do
    for g in $(seq 0 $((NGPU - 1))); do
      if [ $(( $(count_on "$g") + need )) -le "$PER_GPU" ]; then gpu="$g"; break; fi
    done
    [ -z "$gpu" ] && sleep 60
  done
  n="${next%%|*}"
  mkdir -p "runs/$n" && touch "runs/$n/.queued"
  bash cloud/run_variant.sh "$gpu" "$EPOCHS" "$next" &
  sleep 120  # дать процессу подняться на карте, прежде чем снова считать слоты
done
wait
