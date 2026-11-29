#!/usr/bin/env bash
# Очередь вариантов ранкера v2 без простоя карт: bash cloud/screen.sh <файл вариантов> [процессов на GPU=3] [эпох=3]
# Варианты делятся по картам по кругу; на каждой карте работает до N процессов одновременно (xargs -P),
# и как только один заканчивается, сразу стартует следующий из очереди этой карты.
# Строка файла: "имя|аргументы ranker2"; пустые строки и строки с # пропускаются; уже готовые варианты (есть report.json) — тоже.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate
FILE="${1:?файл вариантов}"; PER_GPU="${2:-3}"; EPOCHS="${3:-3}"
NGPU=$(nvidia-smi -L | wc -l)
grep -v -E '^\s*(#|$)' "$FILE" | tr -d '\r' > /tmp/variants.$$
echo "вариантов: $(wc -l < /tmp/variants.$$), карт: $NGPU, процессов на карту: $PER_GPU, эпох: $EPOCHS"
for g in $(seq 0 $((NGPU - 1))); do
  awk -v n="$NGPU" -v g="$g" '(NR - 1) % n == g' /tmp/variants.$$ \
    | xargs -d '\n' -P "$PER_GPU" -I{} bash cloud/run_variant.sh "$g" "$EPOCHS" "{}" &
done
wait
rm -f /tmp/variants.$$
echo "волна закончена"
