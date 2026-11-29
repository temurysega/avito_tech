#!/usr/bin/env bash
set -euo pipefail
cd /workspace/avito
source /venv/main/bin/activate
mkdir -p data
echo "[$(date +%T)] download start"
aria2c -x16 -s16 -k 64M --continue=true --summary-interval=60 --console-log-level=warn -d data -o competition.zip https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip
echo "[$(date +%T)] download done: $(du -h data/competition.zip | cut -f1)"
python -c "import zipfile;z=zipfile.ZipFile(\"data/competition.zip\");z.extractall(\"data\",[n for n in z.namelist() if not n.startswith(\"__MACOSX\")])"
rm -f data/competition.zip
echo "[$(date +%T)] unzip done"; ls data/competition
python -I src/nn_data.py --split val --hmax 256
python -I src/nn_data.py --split test --hmax 256
python -I src/nn_data.py --split train --hmax 256
echo "[$(date +%T)] pack done"; du -sh nn_cache/*
