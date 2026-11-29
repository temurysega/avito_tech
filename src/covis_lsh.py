"""Co-visitation по «видам» объявлений: объявление → корзина по знакам случайных проекций его контентного эмбеддинга (LSH).

На уровне конкретных объявлений co-visitation не работает: 82% кандидатов test уникальны, лишь 14% встречаются в чьей-либо
истории — признак различает кандидатов в 1–2% лент (src/covis_feats.py --coverage-only). Корзины по эмбеддингу плотнее:
«пользователи с объявлениями вида A потом брали объявления вида B».

Пул и защита от утечки — как в src/covis_feats.py: последний снимок на (пользователь, день), 20 свежих объявлений истории
(здесь — их разные корзины); пользователи train прорежены до плотности test; признаки ленты пользователя половины A —
только по снимкам половины B; окно — строго более ранние дни [d-W, d-1].
Признаки кандидата (по корзинам): 0 взвешенная сумма, 1 максимум, 2 сумма с поправкой на популярность обеих корзин, 3 сумма в долях окна;
корзины истории — разные корзины 10 самых свежих событий.

Выход: nn_cache/<split>_h256/alt/c_covis_lsh.npy (кандидатов, 4) float16.

    python -I src/covis_lsh.py --bits 16 --coverage-only
    python -I src/covis_lsh.py --bits 16
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from covis_feats import day_of, feats_for, half_of, ukey, window_tables, KP, KQ  # noqa: E402
from features import open_emb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
CACHE = ROOT / "nn_cache"
SPLITS = ("train", "val", "test")
G = {}


def buckets(split, R, chunk=4_000_000):
    """Корзина каждой строки таблицы эмбеддингов сплита: биты знаков проекций (нулевой вектор → -1)."""
    E = open_emb(split)
    out = np.empty(len(E), np.int32)
    w = (1 << np.arange(R.shape[1], dtype=np.int64))
    for s in range(0, len(E), chunk):
        x = np.asarray(E[s:s + chunk], dtype=np.float32)
        b = ((x @ R) > 0).astype(np.int64) @ w
        b[np.abs(x).sum(1) == 0] = -1
        out[s:s + chunk] = b
    return out


def map_lists(d, col, bk, head):
    """Список индексов эмбеддингов → список разных корзин (в порядке появления), не длиннее head."""
    e = d.select(pl.int_range(pl.len()).alias("r"), pl.col(col)).explode(col)
    idx = e[col].to_numpy()
    ok = ~np.isnan(idx.astype(np.float64)) if idx.dtype.kind == "f" else np.ones(len(idx), bool)
    idx = np.where(ok, idx, -1).astype(np.int64)
    b = np.where(idx >= 0, bk[np.clip(idx, 0, len(bk) - 1)], -1)
    g = pl.DataFrame({"r": e["r"], "b": b}).filter(pl.col("b") >= 0).group_by("r", maintain_order=True).agg(
        pl.col("b").unique(maintain_order=True).head(head))
    return pl.DataFrame({"r": np.arange(d.height, dtype=np.int64)}).join(g.with_columns(pl.col("r").cast(pl.Int64)), on="r", how="left")["b"]


def build_pool(train_rate):
    snaps = []
    for s in SPLITS:
        lf = pl.scan_parquet(sorted((DATA / s / "impressions").glob("*.parquet"))).select(
            "feed_id", "user_id", "timestamp", pl.col("history__item_id__embedding_idx").list.head(60).alias("h"))
        d = lf.with_columns(u=ukey(), d=day_of(pl.col("timestamp"))).drop("user_id").collect()
        if s == "train" and train_rate < 1:
            d = d.filter((pl.col("u").hash(42) % 100000) < int(train_rate * 100000))
        d = d.sort("timestamp").unique(["u", "d"], keep="last")
        d = d.with_columns(h=map_lists(d, "h", G["bk"][s], KP))
        snaps.append(d.select("u", "d", "h").filter(pl.col("h").list.len() > 0))
    P = pl.concat(snaps)
    return P.with_columns(half=pl.Series(half_of(P["u"].to_numpy())))


def pairs_of(P):
    e = P.with_row_index("sid").explode("h").drop_nulls("h")
    j = e.join(e.select("sid", pl.col("h").alias("h2")), on="sid").filter(pl.col("h") != pl.col("h2"))
    return j.select("h", "h2", "d", "half"), e.select("h", "d", "half")


def part_feats(args):
    split, path = args
    d = pl.read_parquet(path, columns=["feed_id", "user_id", "timestamp", "item_id", "item_id__embedding_idx",
                                       "history__item_id__embedding_idx"]).with_columns(u=ukey(), d=day_of(pl.col("timestamp")))
    bk = G["bk"][split]
    n = d["item_id"].list.len().to_numpy()
    items = d["item_id"].explode().to_numpy()
    ce = d["item_id__embedding_idx"].explode().fill_null(-1).to_numpy().astype(np.int64)
    cand = np.where(ce >= 0, bk[np.clip(ce, 0, len(bk) - 1)], -1).astype(np.int64)
    hl = map_lists(d, "history__item_id__embedding_idx", bk, KQ)
    hq = np.full((d.height, KQ), -1, np.int64)
    lens = hl.list.len().fill_null(0).to_numpy()
    flat = hl.explode().drop_nulls().to_numpy()
    hq[np.arange(KQ)[None] < lens[:, None]] = flat
    fd, fh = d["d"].to_numpy(), half_of(d["u"].to_numpy())
    out = np.zeros((len(items), 4), np.float32)
    rep = np.repeat(np.arange(d.height), n)
    for (dd, h) in set(zip(fd.tolist(), fh.tolist())):
        cm = ((fd == dd) & (fh == h))[rep]
        tab = G["T"].get((1 - h, dd))
        if tab is None:
            continue
        x = feats_for(np.maximum(cand[cm], 0), hq[rep[cm]], tab)
        x[cand[cm] < 0] = 0
        out[cm] = x
    return items, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=16)
    ap.add_argument("--window", type=int, default=7)
    ap.add_argument("--train-rate", type=float, default=0.027)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--coverage-only", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    R = np.random.default_rng(0).standard_normal((128, a.bits)).astype(np.float32)
    G["bk"] = {s: buckets(s, R) for s in SPLITS}
    print(f"корзины: {', '.join(f'{s}: {len(v):,} строк, занято корзин {len(np.unique(v[v >= 0])):,}' for s, v in G['bk'].items())} "
          f"({time.time() - t0:.0f}s)", flush=True)
    P = build_pool(a.train_rate)
    n_snap = {(int(h), int(d)): int(c) for h, d, c in P.group_by("half", "d").len().iter_rows()}
    pr, it = pairs_of(P)
    print(f"пул: снимков {P.height}, пар {pr.height:,} ({time.time() - t0:.0f}s)", flush=True)
    days = sorted(set(range(int(P["d"].min()), int(P["d"].max()) + 2)))
    G["T"] = window_tables(pr, it, n_snap, a.window, days)
    del pr, it
    print(f"таблицы окон готовы ({time.time() - t0:.0f}s)", flush=True)
    for s in (("val", "test") if a.coverage_only else ("val", "test", "train")):
        files = sorted((DATA / s / "impressions").glob("*.parquet"))
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(part_feats, [(s, f) for f in files]))
        items = np.concatenate([r[0] for r in res])
        X = np.concatenate([r[1] for r in res])
        ref = np.load(CACHE / f"{s}_h256" / "c_item.npy", mmap_mode="r")
        assert len(items) == len(ref) and np.array_equal(items, ref), f"{s}: порядок кандидатов не совпал с кэшем"
        off = np.load(CACHE / f"{s}_h256" / "c_off.npy")
        ts = np.load(CACHE / f"{s}_h256" / "ts.npy")
        day = (ts.astype(np.int64) + 3 * 3600) // 86400
        fid = np.repeat(np.arange(len(off) - 1), np.diff(off))
        mx = np.full(len(off) - 1, -np.inf)
        mn = np.full(len(off) - 1, np.inf)
        np.maximum.at(mx, fid, X[:, 0])
        np.minimum.at(mn, fid, X[:, 0])
        for dd in np.unique(day):
            fm = day == dd
            if fm.sum() < 50:
                continue
            cm = np.repeat(fm, np.diff(off))
            print(f"  {s} {np.datetime64(int(dd), 'D')}: лент {int(fm.sum())}, кандидатов с co-vis>0 {float((X[cm, 0] > 0).mean()):.3f}, "
                  f"лент, где признак различает кандидатов {float((mx[fm] > mn[fm]).mean()):.3f}", flush=True)
        if not a.coverage_only:
            dst = CACHE / f"{s}_h256" / "alt"
            dst.mkdir(exist_ok=True)
            np.save(dst / "c_covis_lsh.npy", X.astype(np.float16))
            print(f"{s}: сохранён {dst / 'c_covis_lsh.npy'} {X.shape} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
