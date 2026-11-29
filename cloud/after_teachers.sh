#!/usr/bin/env bash
# Дистилляция (эксперимент 4 эксперта): ждём учителей t4_s0 и t5_pal, усредняем их логиты на train (z-score в ленте)
# и учим двух учеников одной конфигурации и сида: с учителем (50% клики + 50% softmax учителя, T=1) и только на кликах.
#   (setsid nohup bash cloud/after_teachers.sh > logs_after_teachers.txt 2>&1 < /dev/null &)
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate >/dev/null
EPOCHS="${EPOCHS:-4}"
until [ -f runs/t4_s0/report.json ] && [ -f runs/t5_pal/report.json ] && [ -f runs/t4_s0/train_logits.npy ] && [ -f runs/t5_pal/train_logits.npy ]; do sleep 120; done
echo "[$(date +%T)] учителя готовы"
python -I src/avg_teacher.py teach_t45 t4_s0 t5_pal --train train_h256 || exit 1
C="--train train_h256 --val val_h256 --test test_h256 --data-device cuda --batch 128 --tokens 16000 --epochs $EPOCHS --evals $((EPOCHS * 4)) --dup --cx --ema 0.999 --lr-muon 0.005 --lr-adam 3e-4"
echo "[$(date +%T)] старт учеников"
python -I src/ranker2.py --name s1_distill --seed 2 $C --teacher teach_t45 --teacher-w 0.5 --dump-train > logs_s1_distill.txt 2>&1 &
python -I src/ranker2.py --name s1_clicks --seed 2 $C > logs_s1_clicks.txt 2>&1 &
wait
echo "[$(date +%T)] ученики готовы: $(grep -h BEST logs_s1_distill.txt logs_s1_clicks.txt | cut -c1-120)"
