"""reports/iter2.json — итерация 2 для PDF эксперта (числа берутся из runs/ и reports/cmp_*.json)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
RUNS = ROOT / "runs"


def j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def proto(run):
    r = j(RUNS / run / "report.json")
    return r.get("proto") or r.get("best")


def f(x, d=4):
    return "—" if x is None else f"{x:.{d}f}"


def ci(p):
    return f"{p['diff']:+.4f} [{p['ci95'][0]:+.4f}; {p['ci95'][1]:+.4f}]"


ref = proto("p2_tr64_binary_pos")
nn = j(R / "cmp_nn_runs.json")["runs"]
hist = j(R / "cmp_hist_effect.json")["runs"]["nn_h32_pal"]
pal = j(R / "cmp_pal_effect.json")["runs"]["nn_h32_pal"]
h64 = j(R / "cmp_h64.json")["runs"]["nn_h64_pal"]
cv64 = j(R / "cmp_covis64.json")["runs"]["p2_tr64_binary_pos_cv_pa"]
bl = j(R / "cmp_blend_final.json")["blend"]
bl2 = j(R / "cmp_blend_lgb_nn.json")["blend"]
ft = j(R / "cmp_check.json")["runs"]["nn_ft_sel"]
pos_bias = [round(x, 2) for x in j(RUNS / "nn_h32_pal" / "report.json")["pos_bias"]]
sub = j(R / "sub_v2.json")

rows = [["модель", "что это", "late NDCG", "парно к эталону LGB на late, 95% CI"],
        ["p2_tr64_binary_pos", "эталон: LightGBM binary + pos, 64/512 частей train, остановка по полному NDCG на early", f(ref["late"]), "—"]]
for name, desc in [("nn_h32_pal", "нейросеть: история 32 события + поправка на позицию (PAL)"),
                   ("nn_h32_nopal", "та же нейросеть без PAL"),
                   ("nn_h0_pal", "та же нейросеть без истории, с PAL"),
                   ("p2_valearly", "LightGBM только на val-early (рандомизированные показы)")]:
    rows.append([name, desc, f(nn[name]["proto"]["late"]), ci(nn[name]["paired_late_vs_ref"])])
rows.append(["nn_h64_pal", "нейросеть, история 64 события", f(proto("nn_h64_pal")["late"]), "к nn_h32_pal: " + ci(h64["paired_late_vs_ref"])])
rows.append(["nn_ft_sel", "nn_h32_pal, дообученная на 70% early (шаг выбран по последним 30% early)", f(ft["proto"]["late"]), ci(ft["paired_late_vs_ref"])])
rows.append(["p2_tr64_binary_pos_cv_pa", "LightGBM + совместные просмотры, предсказание усреднено по pos = 0, 5, 10, 20",
             f(cv64["proto"]["late"]), "к тому же LGB без них (тоже усреднённому): " + ci(cv64["paired_late_vs_ref"])])
rows.append(["BLEND LGB+NN", f"z-score бленд p2_tr64_binary_pos + nn_h32_pal, веса {bl2['weights_fit_on_early']} подобраны на early",
             f(bl2["proto"]["late"]), ci(bl2["paired_late_vs_ref"])])
rows.append(["SUB v2", f"{' + '.join(bl['runs'])}, веса {bl['weights_fit_on_early']} подобраны на early", f(bl["proto"]["late"]), ci(bl["paired_late_vs_ref"])])

sl = lambda d: "; ".join(f"{k}: {v['diff']:+.4f}±{v['se']:.4f} (доля {v['share']:.2f})" if "share" in v else f"{k}: {v['diff']:+.4f}±{v['se']:.4f}"  # noqa: E731
                         for k, v in d.items())

# ожидания public/private из reports/diag_lb2.txt
_lines = (R / "diag_lb2.txt").read_text(encoding="utf-8").splitlines()[1:]
EXPECT = "; ".join(f"{l.split()[0] if not l.strip().startswith('v1') else 'v1'}: public {l.split()[-2]}, private {l.split()[-1]}" for l in _lines if l.strip() and not l.startswith("факт"))
# кривая обучения нейросети
_lc = []
for name, part in [("nn_h32_pal_q1", "¼ (98k лент)"), ("nn_h32_pal_q2", "½ (197k лент)"), ("nn_h32_pal", "все 64 части (394k лент)")]:
    fpath = RUNS / name / "report.json"
    if fpath.exists():
        _lc.append(f"{part}: late {j(fpath)['best']['late']:.4f}")
LC = ("<b>Кривая обучения нейросети</b> (одна архитектура, выбор по early): " + "; ".join(_lc) + ". На всём val: 0.3613 → 0.3614 → 0.3620. "
      "У LightGBM 16 → 64 частей дали +0.0017. Вывод: 4× данных ≈ +0.001, так что полный train (ещё 8×) с этими моделями даст порядка +0.001…0.002. "
      "Разрыв до 0.403 (если это верх public) — около 0.04, его не закрыть ни масштабом, ни блендами: нужен качественно новый сигнал. "
      "Вопрос к эксперту: откуда цифра 0.403 и что известно о подходах лидеров?")

blocks = [
    {"type": "h", "text": "Что изменилось в протоколе"},
    {"type": "bullets", "items": [
        "Утверждения эксперта о времени подтвердились: val = 22.09 (7 542 ленты) + 1 лента 23.09 + 24.09 (6 878) + 2 ленты после полуночи. "
        "early = 7 543, late = 6 880; граница 30/70 по времени — 4 328 лент. На test public ≈ первые 8 580 лент (26.09 и начало 27.09).",
        "LightGBM теперь останавливается по полному NDCG (eval_at=1000) только на early; значение pos на инференсе тоже выбирается по early. "
        "Нейросеть выбирает чекпоинт по early. late используется только для проверки. Сравнения — парные по лентам late с 95% бутстреп-интервалом "
        "(src/protocol.py, src/compare.py).",
        f"Эталон пересчитан: p2_tr64_binary_pos — late {f(ref['late'])}, early {f(ref['early'])}, всё {f(ref['all'])} (pub30 {f(ref['pub30'])}, priv70 {f(ref['priv70'])}).",
        "Нашли шум в самом протоколе: выбор pos по early меняет результат на ±0.003 (на 16 частях с совместными просмотрами выбор pos=0 дал −0.0004, "
        "а при любом фиксированном pos эта модель выигрывала +0.001…+0.003). Перешли на усреднение предсказаний по pos = 0, 5, 10, 20 без выбора.",
    ]},
    {"type": "h", "text": "Результаты (val, поздняя часть = 24.09, 6 880 лент)"},
    {"type": "table", "rows": rows, "widths": [3.6, 7.0, 1.8, 4.6]},
    {"type": "h", "text": "Ответы на вопросы эксперта"},
    {"type": "bullets", "items": [
        f"<b>История в нейросети работает.</b> С историей против без неё (обе с PAL, одинаковые 64 части): {ci(hist['paired_late_vs_ref'])}. "
        f"По срезам late: {sl(hist['slices_late_vs_ref'])}.",
        f"<b>Поправка на позицию (PAL)</b> в нейросети: {ci(pal['paired_late_vs_ref'])} — на грани значимости. Выученный bias по позициям "
        f"0/1/2/5/10/20/50/100/200/290: {pos_bias} — повторяет кривую CTR из EDA, включая подъём в конце ленты.",
        f"<b>Нейросеть одна слабее LightGBM</b> ({ci(nn['nn_h32_pal']['paired_late_vs_ref'])}), но в бленде даёт значимый прирост: "
        f"{ci(bl2['paired_late_vs_ref'])}. Срезы бленда к эталону: {sl(bl2['slices_late_vs_ref'])}.",
        f"<b>Новые объявления</b> (позитив не встречался в 64 частях train — {nn['nn_h32_pal']['slices_late_vs_ref']['pos_is_new_item']['share']:.0%} лент late): "
        f"здесь нейросеть одна лучше LightGBM на {nn['nn_h32_pal']['slices_late_vs_ref']['pos_is_new_item']['diff']:+.4f}±"
        f"{nn['nn_h32_pal']['slices_late_vs_ref']['pos_is_new_item']['se']:.4f}, а на остальных — хуже. Вектор + история переносятся на новые объявления лучше, чем признаки бустинга.",
        "<b>Совместные просмотры:</b> матрица по 448 частям train, не входящим в обучение (238M пар, окно 3, вес 1/расстояние, нормировка на √популярности). "
        "Связь с последними 32 событиями пользователя есть лишь у 1.2% кандидатов val (у позитивов — 3.0%, хотя бы один связанный кандидат — в 43% лент); "
        "доля позитивов среди связанных 4.2% против 1.55%. Как одиночный признак — NDCG ≈ 0.30 (случайный 0.29). "
        f"В LightGBM на 64 частях (усреднение по pos): {ci(cv64['paired_late_vs_ref'])}. На 16 частях было +0.0015 на late и +0.0017 на early.",
        f"<b>Адаптация к случайному показу</b> (дообучение нейросети на 70% early, шаг выбран по оставшимся 30% early): к замороженной модели ≈ "
        f"{ft['proto']['late'] - nn['nn_h32_pal']['proto']['late']:+.4f} на late — в пределах шума (парная SE ≈ 0.0005). LightGBM только на val-early "
        f"сильно хуже train-модели ({ci(nn['p2_valearly']['paired_late_vs_ref'])}).",
        f"<b>Длина истории:</b> 64 события против 32 — {ci(h64['paired_late_vs_ref'])}, прироста нет.",
        "<b>Предсказание следующего действия (GRU)</b> из первого блока эксперта ещё не сделано — это следующий опыт (см. план).",
    ]},
    {"type": "h", "text": "Лидерборд: v1 = 0.3605 на public — это не просадка"},
    {"type": "bullets", "items": [
        "Пайплайн на test в порядке: связь предсказаний с ключевыми признаками та же, что на val (spearman с h_max_last8: 0.613 на test и 0.605 на val; с f1: 0.604 и 0.594).",
        "Ленты public длиннее, чем в val: медиана M 73 против 67, доля M ≥ 200 — 18.8% против 16.2%. NDCG механически падает с длиной ленты: от 0.67 при M &lt; 10 до 0.25 при M ≥ 200. "
        "Время суток тоже влияет: 12–18 МСК — 0.380, 18–24 — 0.358.",
        "Перевзвешивание лент val под состав public (длина ленты × четверть суток) даёт ожидание для v1 <b>0.3616</b>, факт — <b>0.3605</b>: расхождение в пределах шума public (±0.0025). "
        "Случайный порядок на таком составе — 0.283 вместо 0.290 на val.",
        "Подтвердилось, что метрика лидерборда — полный NDCG, а не @30: при @30 ожидалось бы около 0.30.",
        "Ожидания по той же схеме: " + EXPECT + ". Абсолютные числа val и public напрямую не сравнимы — сравниваем сабмиты только между собой.",
        LC,
    ]},
    {"type": "h", "text": "Сабмит v2"},
    {"type": "p", "text": f"Файл submissions/sub_v2.parquet: {sub['desc']}. Формат проверен (2 904 806 пар, без дублей и NaN). "
                          f"Ожидание по late: {f(bl['proto']['late'])} против {f(ref['late'])} у эталона; v1 по новому протоколу на late ≈ {sub['v1_late']}."},
    {"type": "h", "text": "Предлагаемые следующие шаги — нужен выбор эксперта"},
    {"type": "bullets", "items": [
        "<b>1. Предобучение энкодера истории на «следующее действие»</b> (идея эксперта): по историям всех пользователей, включая val/test (метки не нужны), "
        "учить предсказывать вектор следующего объявления; затем (а) признак sim(прогноз, кандидат) в LightGBM, (б) инициализация энкодера истории в нейросети "
        "или вспомогательный лосс.",
        "<b>2. Масштаб нейросети:</b> сейчас 64/512 частей train, 3 эпохи, ~13 мин на 2070S. Нейросеть выходит на плато ~0.362 уже к 1-й эпохе — "
        "надо проверить кривую обучения 16 → 64 → 512 частей (полный train — на арендованной 4090, RAM ≥ 96 ГБ).",
        "<b>3. Ансамбль сидов нейросети</b> (дешёвая прибавка к бленду) и переход LightGBM на полный train с подвыборкой негативов.",
        "<b>4. Совместные просмотры</b> оставить как есть (эффект в шуме) или расширить покрытие: связи на уровне категория→объявление, двухшаговые связи, "
        "item2vec по историям.",
        "Вопрос к эксперту: финальный выбор — по парному приросту на late; веса бленда подобраны на early и зафиксированы. Согласны ли на такую схему для финала, "
        "и стоит ли в финальной модели доучивать на всём val (early+late) с теми же настройками?",
    ]},
]
out = {"title": "Итерация 2 (28.11): проверка рекомендаций эксперта", "blocks": blocks}
(R / "iter2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok")
