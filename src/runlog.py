"""Сохранение «паспорта» запуска для воспроизводимости решения.

snapshot(out_dir, args): копирует весь src/*.py и cloud/* в <out_dir>/code/, пишет env.json
(версии Python и библиотек, GPU, хост, время, команда запуска) и args.json.
Вызывается в начале каждого обучающего скрипта.
"""
import json
import platform
import shutil
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def snapshot(out_dir, args=None):
    out = Path(out_dir)
    code = out / "code"
    code.mkdir(parents=True, exist_ok=True)
    for sub in ("src", "cloud"):
        d = ROOT / sub
        if d.exists():
            (code / sub).mkdir(exist_ok=True)
            for f in d.iterdir():
                if f.is_file() and f.suffix in (".py", ".sh", ".txt", ".md"):
                    shutil.copy2(f, code / sub / f.name)
    env = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname(), "python": sys.version.split()[0],
           "platform": platform.platform(), "argv": sys.argv}
    for mod in ("torch", "numpy", "polars", "lightgbm", "catboost"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            pass
    try:
        import torch
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    (out / "env.json").write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")
    if args is not None:
        (out / "args.json").write_text(json.dumps(vars(args) if hasattr(args, "__dict__") else args, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
