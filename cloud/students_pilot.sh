#!/usr/bin/env bash
# Сервер 1: после учителей t4_s0 и t5_pal — средний учитель teach_t45 и очередь пилотных учеников (до 3 процессов на карте).
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate >/dev/null
until [ -f runs/t4_s0/train_logits.npy ] && [ -f runs/t5_pal/train_logits.npy ] && [ -f runs/t5_pal/report.json ]; do sleep 120; done
echo "[$(date +%T)] учителя готовы"
[ -f runs/teach_t45/train_logits.npy ] || python -I src/avg_teacher.py teach_t45 t4_s0 t5_pal --train train_h256 || exit 1
bash cloud/slot_queue.sh cloud/queue_s1_students.txt 3 6 0
