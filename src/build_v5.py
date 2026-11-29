"""v5 = ансамбль трансформеров (чекпойнты эпохи 1, оценка с головой в fp32) + компактный ранкер + LightGBM.

Компоненты (z-score внутри ленты):
  T — трансформеры: z(t2_s0) + b * z(t3_pal) + a * (z(t_s0) + z(t_s1)), затем снова z;
  M — компактный ранкер с подобранными негативами (matched_full_v1);
  L — LightGBM-основа v1: z(tr64_all_binary_pos) + z(tr64_all_xendcg) + z(валовая модель: OOF valcv_all на val, valfull_all на test).
Итог = (1 - wM - wL) * T + wM * M + wL * L. Сетка b, a, wM, wL; выбор только по early, late — парная проверка.
Пишет также sub_v5_t2 — одиночный t2_s0 (информативная отправка: как val трансформера переносится на public).
Разрезы на late: одна покупка в ленте, длинные ленты (M>100), позитив — объявление, не встречавшееся в train.
Событий из будущего нет: все компоненты обучены на train (и val для L — как в v1), признаки причинные.

    python -I src/build_v5.py reports/v5.txt
Пишет submissions/sub_v5.parquet и reports/v5.json.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from compare import base, slice_diff, zscore  # noqa: E402
from protocol import paired, report, split_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))
    print(*a, flush=True)
    Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")


def pred(k, run, split, fname=None):
    f = RUNS / run / (fname or f"{split}_pred.parquet")
    s = k.select("feed_id", "item_id").join(pl.read_parquet(f), on=["feed_id", "item_id"], how="left", maintain_order="left")["pred"]
    assert s.null_count() == 0 and s.is_finite().all(), (run, split, s.null_count())
    return s.to_numpy().astype(np.float64)


TRF = {"t2_s0": "fp32", "t3_pal": "fp32", "t_s0": "fp32", "t_s1": "fp32"}


def components(k, split):
    z = lambda s: zscore(k, s)  # noqa: E731
    c = {r: z(pred(k, r, split, f"{split}_pred_fp32.parquet")) for r in TRF}
    c["M"] = z(pred(k, "matched_full_v1", split))
    third = "valcv_all" if split == "val" else "valfull_all"
    c["L"] = z(z(pred(k, "tr64_all_binary_pos", split)) + z(pred(k, "tr64_all_xendcg", split)) + z(pred(k, third, split)))
    return c


def blend(k, c, b, a, wm, wl):
    t = zscore(k, c["t2_s0"] + b * c["t3_pal"] + a * (c["t_s0"] + c["t_s1"]))
    return (1 - wm - wl) * t + wm * c["M"] + wl * c["L"]


def main():
    v = base()  # val: feed_id, item_id, target, timestamp, M, new — отсортировано по (feed_id, item_id)
    fv, yv, tv = v["feed_id"].to_numpy(), v["target"].to_numpy(), v["timestamp"].to_numpy()
    early = split_masks(tv)["early"]
    C = components(v, "val")
    from metric import ndcg
    p("Одиночные компоненты на val:")
    for name, s in C.items():
        p(f"  {name:<8} {report(fv, yv, s, tv)}")
    grid = list(itertools.product((0.0, 0.5, 1.0), (0.0, 0.5), (0.0, 0.1, 0.2, 0.3), (0.0, 0.1, 0.2)))
    res = []
    for b, a, wm, wl in grid:
        s = blend(v, C, b, a, wm, wl)
        res.append(((b, a, wm, wl), ndcg(fv[early], yv[early], s[early])))
    res.sort(key=lambda r: -r[1])
    p("Лучшие веса по early (b — t3_pal, a — слабые t_s0/t_s1, wM — компактный ранкер, wL — LightGBM; t2_s0 всегда 1):")
    for w, e in res[:10]:
        p(f"  b={w[0]} a={w[1]} wM={w[2]} wL={w[3]}  early={e:.5f}")
    b, a, wm, wl = res[0][0]
    s_best = blend(v, C, b, a, wm, wl)
    s_t = blend(v, C, b, a, 0.0, 0.0)
    s_t2 = C["t2_s0"]
    rep = report(fv, yv, s_best, tv)
    p(f"v5 (b={b} a={a} wM={wm} wL={wl}): {rep}")
    p(f"  только трансформеры: {report(fv, yv, s_t, tv)}")
    p(f"  late, v5 - трансформеры:  {paired(fv, yv, s_best, s_t, tv)}")
    p(f"  late, v5 - лучший одиночный t2_s0: {paired(fv, yv, s_best, s_t2, tv)}")
    p(f"  late, v5 - LightGBM-основа v1: {paired(fv, yv, s_best, C['L'], tv)}")
    p(f"  late, трансформеры - LightGBM-основа v1: {paired(fv, yv, s_t, C['L'], tv)}")
    p(f"  разрезы late, v5 - трансформеры: {slice_diff(v, s_best, s_t)}")
    p(f"  разрезы late, трансформеры - LightGBM: {slice_diff(v, s_t, C['L'])}")
    p(f"  разрезы late, v5 - LightGBM: {slice_diff(v, s_best, C['L'])}")
    # ---------------- test
    k = pl.read_parquet(ROOT / "sample_submission.parquet").select("feed_id", "item_id")
    Ct = components(k, "test")
    noise = np.random.default_rng(0).random(k.height) * 1e-6  # разбиваем возможные точные ничьи
    for name, st in (("sub_v5", blend(k, Ct, b, a, wm, wl)), ("sub_v5_t2", Ct["t2_s0"])):  # ансамбль и одиночный t2_s0
        sub = k.with_columns(score=pl.Series(st + noise).cast(pl.Float32)).select(
            pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
        dest = ROOT / "submissions" / f"{name}.parquet"
        sub.write_parquet(dest)
        p(f"записан {dest.relative_to(ROOT)}: {len(sub)} строк")
    (ROOT / "reports" / "v5.json").write_text(json.dumps({"weights": {"b": b, "a": a, "wM": wm, "wL": wl}, "val": rep,
                                                          "top_grid": [[list(w), round(e, 5)] for w, e in res[:15]]},
                                                         indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
