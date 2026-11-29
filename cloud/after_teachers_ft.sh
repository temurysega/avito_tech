#!/usr/bin/env bash
# Сервер 1: дообучение учителей на val по фолдам пользователей (ветка для смеси 50/50) и хронологическая проверка (учёба на early → late).
# Шаг из перебора на t2_s0: Muon 1e-4, AdamW 1e-5, 4 эпохи.
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate >/dev/null
until [ -f runs/t4_s0/report.json ] && [ -f runs/t5_pal/report.json ]; do sleep 120; done
for r in t4_s0 t5_pal; do
  python -I src/finetune_val.py --run $r --name ${r}_ft --folds 5 --lr-muon 0.0001 --lr-adam 1e-5 --epochs 4 > logs_${r}_ft.txt 2>&1
  python -I src/finetune_val.py --run $r --name ${r}_ftt --time-check --lr-muon 0.0001 --lr-adam 1e-5 --epochs 4 > logs_${r}_ftt.txt 2>&1
done
echo "[$(date +%T)] дообучение учителей готово"
