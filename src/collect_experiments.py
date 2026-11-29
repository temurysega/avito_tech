"""Собирает reports/experiments.json (таблица + выводы + план) для PDF."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def val_of(name):
    f = RUNS / name / "report.json"
    if not f.exists():
        return {}
    v = json.loads(f.read_text(encoding="utf-8"))["val"]
    return {"ndcg": v["ndcg"], "ndcg30": v["ndcg@30"], "ndcg10": v["ndcg@10"]}


def blend_of(*runs):
    out = subprocess.run([sys.executable, "-I", str(ROOT / "src" / "blend.py"), *runs], capture_output=True, text=True).stdout
    line = [x for x in out.splitlines() if x.startswith("BLEND")][-1]
    d = eval(line.split(" ", 1)[1])  # noqa: S307 — наш собственный вывод
    return {"ndcg": d["ndcg"], "ndcg30": d["ndcg@30"], "ndcg10": d["ndcg@10"]}


T16 = "train 16/512 частей (98k лент, 7.7M строк)"
T64 = "train 64/512 частей (394k лент, 30.9M строк)"
table = [
    {"name": "random", "desc": "случайный порядок", "ndcg": 0.2904},
    {"name": "f1", "desc": "сортировка по одному f1", "ndcg": 0.3279},
    {"name": "h_max_last8", "desc": "сортировка по max косинусу с 8 последними событиями истории", "ndcg": 0.3497},
    {"name": "tr16_basic_nopos", "desc": f"LGB lambdarank, признаки как у бейзлайна организаторов (f1–f5, cat, dot, cos, missing); {T16}", **val_of("tr16_basic_nopos")},
    {"name": "valcv_all", "desc": "LGB lambdarank только на val, 5-fold по лентам (OOF), все признаки", **val_of("valcv_all")},
    {"name": "tr16_all_nopos", "desc": f"LGB lambdarank, все признаки, без pos; {T16}", **val_of("tr16_all_nopos")},
    {"name": "tr16_all_pos", "desc": f"то же + pos как признак, на инференсе pos=0 (с pos=10: 0.3644); {T16}", **val_of("tr16_all_pos")},
    {"name": "tr16_all_ulm", "desc": f"Unbiased LambdaMART (LightGBM Dataset(position=pos)); {T16}", **val_of("tr16_all_ulm")},
    {"name": "tr16_all_pos_trunc300", "desc": f"lambdarank + pos, truncation_level=300; {T16}", **val_of("tr16_all_pos_trunc300")},
    {"name": "tr16_all_xendcg", "desc": f"rank_xendcg, без pos; {T16}", **val_of("tr16_all_xendcg")},
    {"name": "tr16_all_binary_pos", "desc": f"binary logloss + pos (pos=10 на инференсе); {T16}", **val_of("tr16_all_binary_pos")},
    {"name": "valcv_stack", "desc": "val 5-fold со скорами двух train-моделей как признаками", **val_of("valcv_stack")},
    {"name": "tr64_all_binary_pos", "desc": f"binary + pos; {T64}", **val_of("tr64_all_binary_pos")},
    {"name": "tr64_all_xendcg", "desc": f"rank_xendcg без pos; {T64}", **val_of("tr64_all_xendcg")},
    {"name": "BLEND-2", "desc": "z-score бленд tr64_binary_pos + tr64_xendcg", **blend_of("tr64_all_binary_pos", "tr64_all_xendcg")},
    {"name": "SUB v1 (оценка)", "desc": "tr64_binary_pos + tr64_xendcg + модель на val. На val оценено с OOF valcv_all вместо "
     "модели на всём val. Это готовый файл сабмита submissions/sub_v1_blend3.parquet",
     **blend_of("tr64_all_binary_pos", "tr64_all_xendcg", "valcv_all")},
    {"name": "BLEND-5", "desc": "z-score бленд tr64 ×2 + tr16_ulm + tr16_trunc300 + valcv_all", **blend_of("tr64_all_binary_pos", "tr64_all_xendcg", "tr16_all_ulm", "tr16_all_pos_trunc300", "valcv_all")},
]

conclusions = [
    "Признаки истории дают основной прирост над бейзлайном организаторов: 0.347 → 0.361 на тех же данных.",
    "Учёт позиции помогает стабильно, но умеренно (+0.003…0.005): pos-признак с константой на инференсе, ULM и xendcg близки. "
    "Значение pos на инференсе важно: pos=10 лучше pos=0 на всех моделях (0.3645 → 0.3669 у binary).",
    "Модель только на 14k лент val (in-distribution) почти догоняет модель на 98k лент train — сдвиг train→test существенный, "
    "val-данные ценны. Простой стекинг на val не помог (0.3646), бленд по z-score помог.",
    "4× данных train дают лишь +0.0017 → градиентный бустинг на этих признаках близок к потолку; дальше нужны новые сигналы "
    "(последовательность истории целиком, co-visitation, нейросеть) и/или полный train.",
    "Все train-модели останавливались по early stopping на val, поэтому их числа на val чуть оптимистичны (одинаково для всех). "
    "Честная оценка — только OOF valcv_all.",
    "Критично: ничьи в score считаются пессимистично. Наивное усреднение рангов создаёт ничьи и роняет NDCG 0.367 → 0.360. "
    "В сабмите ничьи разбиваем микрошумом.",
    "Шум оценки: std NDCG по лентам ≈ 0.23 → стандартная ошибка среднего на val ≈ 0.0019, для парной разницы двух моделей "
    "≈ 0.0013; на public (~8.5k лент) ≈ 0.0025. Разницы меньше ~0.003 — в пределах шума; сравнивать парно по лентам, "
    "а не одним числом на лидерборде.",
]

plan = [
    "<b>Нейросеть (основной кандидат на топ).</b> Listwise-модель на ленту: кандидаты (item-эмбеддинг, f1..f5, категория) → "
    "target-attention к истории (item-эмбеддинг + event_type + event_source + категория + позиция события) → self-attention между "
    "кандидатами ленты → score. Лосс — softmax по ленте (ListNet/ListMLE) или LambdaLoss + вспомогательный BCE. "
    "Дебайсинг позиции в стиле PAL: logit = rel(x) + bias(pos) на train, на инференсе только rel(x). Обучение на всём train "
    "(3.15M лент), дообучение на val с малым lr; финал — train+val.",
    "<b>GBDT на полном train</b> с подвыборкой негативов (все позитивы + 20–30% негативов), CatBoost YetiRank (GPU) vs LightGBM; "
    "подбор гиперпараметров на val; несколько сидов.",
    "<b>Сравнить схемы дебайсинга:</b> pos-признак / ULM / IPW (веса 1/propensity(pos) по кривой CTR) / обучение только на верхних "
    "позициях (pos < 20, где exposure ≈ 1) / PAL-голова у нейросети.",
    "<b>Новые признаки:</b> item2item co-visitation по историям всех пользователей (все сплиты) и похожесть кандидата на историю "
    "через co-visitation; item2vec/ALS по последовательностям истории; агрегаты пользователя (активность, разнообразие категорий, "
    "доли event_type); взаимодействия f1..f5 с историей; признаки на уровне ленты (насколько кандидат выделяется среди ленты).",
    "<b>Как использовать val:</b> (а) только валидация; (б) обучение train+val с повышенным весом val; (в) fine-tune NN на val. "
    "Для честной оценки (б)/(в) — K-fold по val.",
    "<b>Вопросы к эксперту:</b> какой NDCG финальный (полный или @30)? Стоит ли учиться прямо под @30 (truncation)? "
    "Какие event_type соответствуют целевым действиям (по частоте 1 — вероятно, просмотр)? Допустимо ли использовать будущие "
    "события из историй других лент теста (утечка мала, но правила надо проверить)?",
]

compute = [
    "Локально: RTX 2070 Super 8 ГБ, 32 ГБ RAM. Признаки на GPU — ~10 с на часть train; LightGBM на 31M строк занял ~26 ГБ RAM "
    "и 11 мин — это потолок локальной машины (64 из 512 частей train).",
    "GBDT на полном train: важнее RAM, чем GPU — сервер на 32+ ядра и 128–256 ГБ RAM (или подвыборка негативов). "
    "CatBoost GPU помещается в 24 ГБ 4090 при подвыборке.",
    "Нейросеть: 1×4090 хватает для итераций (train-эмбеддинги 10.4 ГБ int8 + impressions ~10 ГБ держим в RAM, RAM ≥ 64–128 ГБ, "
    "NVMe ≥ 200 ГБ). 4×4090 полезны для параллельного перебора гиперпараметров и сидов и для финального ансамбля "
    "(4 независимых запуска), а не для DDP одной модели.",
]

repro = r"""pip install polars lightgbm catboost torch reportlab matplotlib
python -I src/eda.py reports/eda.txt                 # EDA
python -I src/features.py --split val                # признаки (GPU)
python -I src/features.py --split test
python -I src/features.py --split train --stride 8   # 64 из 512 частей
python -I src/train_lgb.py --name tr64_all_binary_pos --feats all --use-pos --pos-value 10 \
    --objective binary --train-stride 8
python -I src/train_lgb.py --name tr64_all_xendcg --feats all --objective rank_xendcg --train-stride 8
python -I src/train_lgb.py --name valcv_all --feats all --val-cv 5 --lr 0.03 --leaves 31 \
    --min-leaf 100
python -I src/predict.py run tr64_all_binary_pos ; python -I src/predict.py run tr64_all_xendcg
python -I src/predict.py valfull valfull_all --rounds 180      # 3 сида на всём val
python -I src/predict.py blend sub_v1_blend3 tr64_all_binary_pos tr64_all_xendcg valfull_all
python -I src/check_submission.py submissions/sub_v1_blend3.parquet"""

exps = {
    "subtitle": "Отчёт для эксперта. Всё посчитано локально на val (14 423 ленты, случайный порядок показа, как test). "
                "Код: src/, признаки: features/, модели: runs/.",
    "table": table, "conclusions": conclusions, "plan": plan, "compute": compute, "repro": repro,
    "importance_run": "tr64_all_binary_pos",
}
(ROOT / "reports" / "experiments.json").write_text(json.dumps(exps, ensure_ascii=False, indent=2), encoding="utf-8")
print("ok")
