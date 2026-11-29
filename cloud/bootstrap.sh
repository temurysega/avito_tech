#!/usr/bin/env bash
# Полная подготовка нового сервера одной командой: пакеты, данные, упаковка для ранкера, признаки популярности.
# Использование (из корня проекта на сервере): bash cloud/bootstrap.sh
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate
URL=https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip

echo "[$(date +%T)] пакеты"
(command -v uv >/dev/null && uv pip install -q torch polars pyarrow numpy lightgbm catboost) || pip install -q torch polars pyarrow numpy lightgbm catboost
command -v aria2c >/dev/null || (apt-get update -qq && apt-get install -y -qq aria2) >/dev/null 2>&1
python -c "import torch; print('torch', torch.__version__, 'GPU:', torch.cuda.device_count(), torch.cuda.get_device_name(0))"

mkdir -p data
if [ ! -d data/competition ]; then
  echo "[$(date +%T)] скачивание архива"
  aria2c -x16 -s16 -k 64M --continue=true --summary-interval=120 --console-log-level=warn -d data -o competition.zip "$URL"
  echo "[$(date +%T)] распаковка"
  python -c "import zipfile; z = zipfile.ZipFile('data/competition.zip'); z.extractall('data', [n for n in z.namelist() if not n.startswith('__MACOSX')])"
  rm -f data/competition.zip
fi

echo "[$(date +%T)] упаковка (история 256 событий)"
for s in val test train; do
  [ -f "nn_cache/${s}_h256/c_off.npy" ] || python -I src/nn_data.py --split "$s" --hmax 256
done

echo "[$(date +%T)] признаки популярности (без утечки, плотность train как в test)"
[ -f nn_cache/train_h256/c_x.npy ] || python -I src/pop_feats.py --window 2 --train-rate 0.027

echo "[$(date +%T)] готово"
du -sh nn_cache/*
