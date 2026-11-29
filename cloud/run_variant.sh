#!/usr/bin/env bash
# Один вариант ранкера v2 на заданной карте: bash cloud/run_variant.sh <gpu> <эпох> "<имя|аргументы>"
# Оценка (и чекпойнт) каждые ¼ эпохи; иначе — переменная окружения EVALS (всего оценок за обучение).
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate >/dev/null
GPU="$1"; EPOCHS="$2"; LINE="$3"
NAME="${LINE%%|*}"; ARGS="${LINE#*|}"
if [ -f "runs/$NAME/report.json" ]; then echo "[$(date +%T)] $NAME уже готов — пропуск"; exit 0; fi
echo "[$(date +%T)] start $NAME on GPU $GPU: $ARGS"
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES="$GPU" python -I src/ranker2.py --name "$NAME" --seed 0 --train train_h256 --val val_h256 --test test_h256 \
  --data-device cuda --batch 128 --tokens 16000 --epochs "$EPOCHS" --evals "${EVALS:-$((EPOCHS * 4))}" $ARGS > "logs_$NAME.txt" 2>&1
echo "[$(date +%T)] done $NAME (exit $?): $(grep -h BEST "logs_$NAME.txt" | cut -c1-120)"
