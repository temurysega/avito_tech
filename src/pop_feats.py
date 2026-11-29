"""Признаки популярности объявления без утечки и с одинаковым смыслом в train / val / test.

Для кандидата X ленты f пользователя u в день d (МСК) считаем в окне дней [d-W, d+W]:
  hist  — сколько РАЗНЫХ других пользователей имели X в снимке истории, сделанном в эти дни;
  expo  — сколько раз X был кандидатом в лентах других пользователей в эти дни;
  и то же, делённое на число снимков / лент в окне (плотность в train и test сильно разная).
Свои снимки пользователя u (более ранние и более поздние ленты) вычитаются: в более позднем снимке лежат клики
этой же ленты — это утечка. Анонимные пользователи (user_id = 0) не связываются между лентами.

Выход: nn_cache/<split>_h256/c_x.npy, float16 (число кандидатов, 6), в порядке кандидатов nn_cache.
С --causal окно — только строго более ранние дни [d-W, d-1] (никаких снимков из будущего) → alt/c_x_causal<W>.npy.

    python -I src/pop_feats.py --window 2
"""
import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
CACHE = ROOT / "nn_cache"
SPLITS = ("train", "val", "test")


def day_of(ts):
    return ((ts.cast(pl.Int64) + 3 * 3600) // 86400).cast(pl.Int32)


def ukey():
    # анонимные (user_id = 0) — отдельный «пользователь» на каждую ленту
    return pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64)).otherwise(-pl.col("feed_id").cast(pl.Int64))


def scan(split, cols):
    return pl.scan_parquet(sorted((DATA / split / "impressions").glob("*.parquet"))).select(cols)


def build_tables(train_rate):
    """Тройки (пользователь, объявление, день) из историй и из кандидатов — все сплиты вместе.

    Train берётся по подвыборке пользователей (train_rate), чтобы лент в день было столько же, сколько в val/test
    (~7 тыс.): иначе в train почти у всех объявлений есть счётчики, а в test — у 10–13%, и модель учится не тому.
    """
    t0 = time.time()
    hist, cand, dens = [], [], []
    for s in SPLITS:
        base = scan(s, ["feed_id", "user_id", "timestamp", "item_id", "history__item_id"]).with_columns(u=ukey(), d=day_of(pl.col("timestamp")))
        if s == "train" and train_rate < 1:
            base = base.filter((pl.col("u").hash(42) % 100000) < int(train_rate * 100000))
        h = base.select("u", "d", pl.col("history__item_id").alias("item")).explode("item").drop_nulls().unique().collect(engine="streaming")
        c = base.select("u", "d", pl.col("item_id").alias("item")).explode("item").drop_nulls().collect(engine="streaming")
        hist.append(h)
        cand.append(c)
        dens.append(base.group_by("d").agg(n_snap=pl.col("u").n_unique(), n_feed=pl.len()).collect())
        print(f"  {s}: hist triples={len(h):,} cand rows={len(c):,} t={time.time() - t0:.0f}s", flush=True)
    H = pl.concat(hist).unique()
    C = pl.concat(cand)
    D = pl.concat(dens).group_by("d").agg(pl.col("n_snap").sum(), pl.col("n_feed").sum()).sort("d")
    return H, C, D


def keyed_counts(df, by_user):
    """Сортированные ключи и счётчики: (item, day) -> count; с by_user — (u, item, day) -> count."""
    if by_user:
        g = df.group_by("u", "item", "d").agg(n=pl.len())
    else:
        g = df.group_by("item", "d").agg(n=pl.len())
    return g


def lookup(keys_sorted, vals, q):
    pos = np.searchsorted(keys_sorted, q)
    pos = np.minimum(pos, len(keys_sorted) - 1)
    hit = keys_sorted[pos] == q
    return np.where(hit, vals[pos], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--train-rate", type=float, default=0.027, help="доля пользователей train в пуле счётчиков (плотность как в test)")
    ap.add_argument("--causal", action="store_true",
                    help="только строго более ранние дни [d-W, d-1] (без будущего); пишет nn_cache/<split>_h256/alt/c_x_causal<W>.npy")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    a = ap.parse_args()
    t0 = time.time()
    H, C, D = build_tables(a.train_rate)
    d0 = int(D["d"].min())
    nd = int(D["d"].max()) - d0 + 1
    n_snap = np.zeros(nd + 2 * a.window + 2)
    n_feed = np.zeros_like(n_snap)
    n_snap[D["d"].to_numpy() - d0 + a.window] = D["n_snap"].to_numpy()
    n_feed[D["d"].to_numpy() - d0 + a.window] = D["n_feed"].to_numpy()
    # глобальные счётчики по (item, day) и свои — по (u, item, day)
    th = keyed_counts(H, False)
    tc = keyed_counts(C, False)
    oh = H.with_columns(n=pl.lit(1, dtype=pl.UInt32))  # тройки уникальны: свой снимок даёт ровно 1
    oc = keyed_counts(C, True)
    print(f"tables: hist(item,day)={len(th):,} cand(item,day)={len(tc):,} own_hist={len(oh):,} own_cand={len(oc):,} t={time.time() - t0:.0f}s", flush=True)
    del H, C

    def pack2(df):
        k = (df["item"].cast(pl.Int64).to_numpy() << 8) | (df["d"].to_numpy().astype(np.int64) - d0 + 16)
        o = np.argsort(k)
        return k[o], df["n"].to_numpy()[o]

    def pack3(df):
        # пользователь × объявление в 64 бита через хеш; день — младшие 8 бит
        hu = (df["u"].cast(pl.Int64).to_numpy() * 0x9E3779B1 + df["item"].cast(pl.Int64).to_numpy()) & ((1 << 55) - 1)
        k = (hu << 8) | (df["d"].to_numpy().astype(np.int64) - d0 + 16)
        o = np.argsort(k)
        return k[o], df["n"].to_numpy()[o]

    kh, vh = pack2(th)
    kc, vc = pack2(tc)
    koh, voh = pack3(oh)
    koc, voc = pack3(oc)
    del th, tc, oh, oc
    print(f"keys sorted t={time.time() - t0:.0f}s", flush=True)

    for s in a.splits:
        # кандидаты в порядке nn_cache: части parquet в том же порядке, explode сохраняет порядок
        out, items = [], []
        for f in sorted((DATA / s / "impressions").glob("*.parquet")):
            df = pl.read_parquet(f, columns=["feed_id", "user_id", "timestamp", "item_id"]).with_columns(u=ukey(), d=day_of(pl.col("timestamp")))
            ex = df.select("u", "d", pl.col("item_id").alias("item")).explode("item")
            item = ex["item"].cast(pl.Int64).to_numpy()
            items.append(ex["item"].to_numpy())
            dd = ex["d"].to_numpy().astype(np.int64) - d0 + 16
            hu = (ex["u"].cast(pl.Int64).to_numpy() * 0x9E3779B1 + item) & ((1 << 55) - 1)
            hist_c = np.zeros(len(item))
            expo_c = np.zeros(len(item))
            snaps = np.zeros(len(item))
            feeds = np.zeros(len(item))
            for w in (range(-a.window, 0) if a.causal else range(-a.window, a.window + 1)):
                q2 = (item << 8) | (dd + w)
                q3 = (hu << 8) | (dd + w)
                hist_c += lookup(kh, vh, q2) - lookup(koh, voh, q3)
                expo_c += lookup(kc, vc, q2) - lookup(koc, voc, q3)
                idx = dd - 16 + w + a.window
                snaps += n_snap[idx]
                feeds += n_feed[idx]
            hist_c = np.maximum(hist_c, 0)
            expo_c = np.maximum(expo_c, 0)
            x = np.stack([np.log1p(hist_c), np.log1p(expo_c), np.log1p(hist_c / np.maximum(snaps, 1) * 1e4),
                          np.log1p(expo_c / np.maximum(feeds, 1) * 1e3), hist_c / (expo_c + 5.0), np.log1p(np.minimum(expo_c, 50))], 1)
            out.append(x.astype(np.float16))
        X = np.concatenate(out)
        dst = CACHE / f"{s}_h256" / "c_x.npy"
        if a.causal:  # отдельная папка: nn_data.load читает только *.npy верхнего уровня
            (CACHE / f"{s}_h256" / "alt").mkdir(exist_ok=True)
            dst = CACHE / f"{s}_h256" / "alt" / f"c_x_causal{a.window}.npy"
        ref = np.load(CACHE / f"{s}_h256" / "c_item.npy", mmap_mode="r")
        assert len(X) == len(ref) and np.array_equal(np.concatenate(items), ref), f"{s}: порядок кандидатов не совпал с nn_cache"
        np.save(dst, X)
        print(f"{s}: saved {dst} shape={X.shape}; share hist>0={float((X[:, 0] > 0).mean()):.3f} expo>0={float((X[:, 1] > 0).mean()):.3f} "
              f"mean rate={float(X[:, 2].astype(np.float32).mean()):.3f} t={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
