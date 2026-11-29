#!/usr/bin/env bash
# Подготовка арендованной машины: зависимости, данные, упаковка для ранкера v2.
# Использование: bash cloud/setup.sh "<публичная ссылка Яндекс Диска на архив соревнования>"
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate
LINK="${1:?нужна публичная ссылка на архив}"

# в базовом образе CUDA без PyTorch — ставим torch под CUDA 12.4 (подходит драйверам с Max CUDA 12.4+)
python -c "import torch" 2>/dev/null || pip install -q torch --index-url https://download.pytorch.org/whl/cu124
(command -v uv >/dev/null && uv pip install -q polars pyarrow lightgbm catboost numpy) || pip install -q polars pyarrow lightgbm catboost numpy
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

mkdir -p data
if [ ! -d data/competition ]; then
  # прямую ссылку на скачивание выдаёт API Яндекс Диска по публичной ссылке
  HREF=$(curl -s "https://cloud-api.yandex.net/v1/disk/public/resources/download?public_key=$(python -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1]))' "$LINK")" \
         | python -c 'import sys,json;print(json.load(sys.stdin)["href"])')
  curl -L "$HREF" -o data/competition.zip
  python -c "import zipfile;z=zipfile.ZipFile('data/competition.zip');z.extractall('data',[n for n in z.namelist() if not n.startswith('__MACOSX')])"
  rm -f data/competition.zip
fi
ls data/competition

# упаковка: история до 256 событий; весь train (stride 1)
python -I src/nn_data.py --split val --hmax 256
python -I src/nn_data.py --split test --hmax 256
python -I src/nn_data.py --split train --hmax 256
du -sh nn_cache/*
