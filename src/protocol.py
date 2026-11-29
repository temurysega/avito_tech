"""Протокол оценки (с 2026-11-28, по совету эксперта).

val делится по времени:
  early = 22.09 (+ одна лента 23.09) — 7 543 ленты: выбор итераций, параметров, весов бленда;
  late  = 24.09 (+ 2 ленты после полуночи) — 6 880 лент: только проверка заранее выбранных вариантов.
Дополнительно для справки: pub30 / priv70 — первые ~30% лент по времени и остальные (как у организаторов на test).
Главная метрика — полный NDCG; сравнение моделей — парное по лентам late с 95% бутстреп-интервалом.
"""
import numpy as np
import polars as pl

LATE_FROM_TS = 1790197200  # 2026-09-23 21:00 UTC = 2026-09-24 00:00 МСК
PUB30_TO_TS = 1790079360   # граница 30% лент val по времени (включительно, одинаковые ts вместе)


def split_masks(ts):
    ts = np.asarray(ts)
    return {"all": np.ones(len(ts), bool), "early": ts < LATE_FROM_TS, "late": ts >= LATE_FROM_TS,
            "pub30": ts <= PUB30_TO_TS, "priv70": ts > PUB30_TO_TS}


def report(feed, y, s, ts):
    from metric import ndcg
    out = {}
    for name, m in split_masks(ts).items():
        out[name] = round(ndcg(feed[m], y[m], s[m]), 5)
    out["late@30"] = round(ndcg(feed[ts >= LATE_FROM_TS], y[ts >= LATE_FROM_TS], s[ts >= LATE_FROM_TS], 30), 5)
    return out


def paired(feed, y, s_new, s_ref, ts, part="late", n_boot=2000, seed=0):
    """Парная разница NDCG (new - ref) по лентам части part + 95% бутстреп-интервал."""
    from metric import ndcg_per_feed
    m = split_masks(ts)[part]
    _, a = ndcg_per_feed(feed[m], y[m], s_new[m])
    _, b = ndcg_per_feed(feed[m], y[m], s_ref[m])
    d = a - b
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"diff": round(float(d.mean()), 5), "ci95": [round(float(np.quantile(boots, 0.025)), 5), round(float(np.quantile(boots, 0.975)), 5)],
            "se": round(float(d.std() / np.sqrt(len(d))), 5), "n_feeds": int(len(d))}
