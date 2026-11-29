#!/usr/bin/env bash
# Полный конвейер на арендованной машине (после cloud/setup.sh).
# Стадии запускаются по отдельности: bash cloud/pipeline.sh <стадия>
#   teachers  — N моделей на кликах (разные сиды) с сохранением логитов на train; по одной на GPU параллельно
#   teacher   — среднее логитов учителей
#   students  — ученики: 0.5·клики + 0.5·учитель
#   finetune  — дообучение каждой модели на val по фолдам пользователей
# Число GPU берётся из nvidia-smi; каждая модель занимает одну карту.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate
STAGE="${1:?стадия: teachers|teacher|students|finetune}"
NGPU=$(nvidia-smi -L | wc -l)
COMMON="--train train_h256 --val val_h256 --test test_h256 --data-device cuda --batch 128 --tokens 16000 --epochs 10 --evals 10 --dup"

run_parallel () {  # $1 = префикс имени, $2.. = сиды; на каждую карту по процессу
  local prefix=$1; shift
  local i=0
  for seed in "$@"; do
    gpu=$((i % NGPU))
    CUDA_VISIBLE_DEVICES=$gpu nohup python -I src/ranker2.py --name "${prefix}_s${seed}" --seed "$seed" $COMMON $EXTRA \
      > "logs_${prefix}_s${seed}.txt" 2>&1 &
    i=$((i + 1))
    if [ $((i % NGPU)) -eq 0 ]; then wait; fi
  done
  wait
}

case "$STAGE" in
  teachers) EXTRA="--dump-train"; run_parallel t "${@:2}" ;;
  teacher)  python -I src/avg_teacher.py teacher_main "${@:2}" --train train_h256 ;;
  students) EXTRA="--teacher teacher_main --teacher-w 0.5"; run_parallel st "${@:2}" ;;
  finetune) for r in "${@:2}"; do python -I src/finetune_val.py --run "$r" --name "${r}_ft" --folds 5 --seeds 3 --epochs 4 --batch 128 --tokens 16000; done ;;
  *) echo "неизвестная стадия $STAGE"; exit 1 ;;
esac
