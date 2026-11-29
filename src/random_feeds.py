"""Есть ли в train ленты, показанные в случайном порядке (как val/test)? Детектор по согласию позиции с признаками.

1. LightGBM учится предсказывать нормированный ранг позиции показа (pos) по признакам кандидата на одних частях train.
2. На других частях для каждой ленты: rho = Spearman(предсказание, pos), z = rho * sqrt(M - 1).
   Для ленты в случайном порядке z ~ N(0, 1); для ленты в порядке продового ранкера z >> 0.
3. Калибровка: в 2% лент отложенной части позиции перемешиваются («специальная партия») — смотрим, как детектор их видит,
   и сравниваем долю лент с малым z в партии 0% и 2%.

    python -I src/random_feeds.py reports/random_feeds.txt
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
FEAT = sorted((ROOT / "features" / "train").glob("*.parquet"))
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))
    print(*a, flush=True)
    Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")


DROP = {"feed_id", "item_id", "target", "pos", "timestamp"}


def load(files):
    d = pl.concat([pl.read_parquet(f) for f in files], how="vertical_relaxed")
    d = d.with_columns(r=((pl.col("pos").rank("ordinal").over("feed_id") - 1) / (pl.len().over("feed_id") - 1).clip(1)).cast(pl.Float32))
    return d


def zstats(d, pred, pos_col="pos"):
    """Spearman между предсказанием и позицией внутри ленты и z = rho * sqrt(M-1)."""
    x = d.select("feed_id", "timestamp", pl.col(pos_col).alias("ps")).with_columns(pr=pl.Series(pred))
    x = x.with_columns(a=pl.col("pr").rank("average").over("feed_id"), b=pl.col("ps").rank("average").over("feed_id"))
    g = x.group_by("feed_id").agg(rho=pl.corr("a", "b"), M=pl.len(), ts=pl.col("timestamp").first())
    return g.with_columns(z=pl.col("rho").fill_nan(0).fill_null(0) * (pl.col("M") - 1).sqrt())


def main():
    tr_files, ev_files = FEAT[0:48:8], FEAT[4:64:5]  # 6 частей на обучение детектора, 12 других — на проверку
    tr = load(tr_files)
    cols = [c for c in tr.columns if c not in DROP | {"r"} and tr[c].dtype.is_numeric()]
    p(f"обучение детектора: {tr['feed_id'].n_unique()} лент, {tr.height} кандидатов, признаков {len(cols)}")
    ds = lgb.Dataset(tr.select(cols).to_numpy().astype(np.float32), tr["r"].to_numpy(), free_raw_data=True)
    m = lgb.train({"objective": "regression", "learning_rate": 0.1, "num_leaves": 127, "min_data_in_leaf": 200, "feature_fraction": 0.8,
                   "bagging_fraction": 0.5, "bagging_freq": 1, "num_threads": 16, "verbose": -1}, ds, num_boost_round=300)
    del tr, ds
    imp = sorted(zip(m.feature_importance("gain"), cols), reverse=True)[:12]
    p("главные признаки позиции:", ", ".join(f"{c}={g / 1e6:.1f}M" for g, c in imp))
    ev = load(ev_files)
    pred = m.predict(ev.select(cols).to_numpy().astype(np.float32), num_threads=16)
    g = zstats(ev, pred)
    p(f"проверочные части: {g.height} лент")
    for lo, hi in ((2, 20), (20, 50), (50, 100), (100, 200), (200, 10000)):
        s = g.filter((pl.col("M") >= lo) & (pl.col("M") < hi))
        if s.height == 0:
            continue
        z = s["z"].to_numpy()
        p(f"  M в [{lo},{hi}): лент={s.height:>7} rho медиана={float(np.median(s['rho'].fill_nan(0).fill_null(0).to_numpy())):.3f} "
          f"z: p1={np.quantile(z, .01):.1f} p5={np.quantile(z, .05):.1f} p50={np.median(z):.1f} | доля z<2={np.mean(z < 2):.4f} z<3={np.mean(z < 3):.4f}")
    # ---- калибровка: перемешиваем позиции в 2% лент с M>=50
    rng = np.random.default_rng(0)
    big = g.filter(pl.col("M") >= 50)["feed_id"].to_numpy()
    special = set(rng.choice(big, size=max(1, int(0.02 * len(big))), replace=False).tolist())
    ev2 = ev.with_columns(sp=pl.col("feed_id").is_in(list(special)))
    shuf = ev2.with_columns(u=pl.Series(rng.random(ev2.height))).with_columns(
        pos2=pl.when(pl.col("sp")).then(pl.col("u").rank("ordinal").over("feed_id")).otherwise(pl.col("pos").cast(pl.UInt32)))
    g2 = zstats(shuf, pred, "pos2").filter(pl.col("M") >= 50).with_columns(sp=pl.col("feed_id").is_in(list(special)))
    zs, zr = g2.filter(pl.col("sp"))["z"].to_numpy(), g2.filter(~pl.col("sp"))["z"].to_numpy()
    p(f"калибровка (M>=50): перемешанные ленты z: среднее={zs.mean():.2f} sd={zs.std():.2f} доля z<3={np.mean(zs < 3):.3f}; "
      f"настоящие: доля z<3={np.mean(zr < 3):.4f}")
    p(f"  партия 0%: доля лент с z<3 = {np.mean(g.filter(pl.col('M') >= 50)['z'].to_numpy() < 3):.4f}; "
      f"партия 2%: {np.mean(g2['z'].to_numpy() < 3):.4f}")
    # ---- где кандидаты в «случайные»: по времени
    cand = g.filter((pl.col("M") >= 50) & (pl.col("z") < 3))
    p(f"кандидатов в случайные ленты (M>=50, z<3): {cand.height} из {g.filter(pl.col('M') >= 50).height}")
    if cand.height:
        h = g.filter(pl.col("M") >= 50).with_columns(day=(pl.col("ts") // 86400), low=pl.col("z") < 3).group_by("day").agg(
            n=pl.len(), share_low=pl.col("low").mean()).sort("day")
        p("по дням (день, лент, доля z<3):", "; ".join(f"{r[0]}:{r[1]}:{r[2]:.4f}" for r in h.iter_rows()))
    g.write_parquet(ROOT / "reports" / "random_feeds_z.parquet")


if __name__ == "__main__":
    main()
