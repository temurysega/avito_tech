"""Точная NDCG как у организаторов: бинарный gain, log2-дисконт, пессимистичные ничьи,
среднее по лентам, лента без позитивов = 1."""
import numpy as np


def ndcg(feed_id, target, score, k=None):
    feed_id = np.asarray(feed_id)
    y = np.asarray(target, dtype=np.float64)
    s = np.asarray(score, dtype=np.float64)
    # сортировка: лента, score по убыванию, при равенстве — сначала негативы
    o = np.lexsort((y, -s, feed_id))
    f, yy = feed_id[o], y[o]
    start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    sizes = np.diff(np.r_[start, len(f)])
    rank = np.arange(len(f)) - np.repeat(start, sizes)  # 0-based
    disc = 1.0 / np.log2(rank + 2)
    if k is not None:
        disc = np.where(rank < k, disc, 0.0)
    dcg = np.add.reduceat(yy * disc, start)
    oi = np.lexsort((-y, feed_id))
    yi = y[oi]
    idcg = np.add.reduceat(yi * disc, start)  # тот же порядок лент и размеры
    v = np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1), 1.0)
    return float(v.mean())


def ndcg_per_feed(feed_id, target, score, k=None):
    """(уникальные feed_id по возрастанию, NDCG каждой ленты) — для парных сравнений."""
    feed_id = np.asarray(feed_id)
    y = np.asarray(target, dtype=np.float64)
    s = np.asarray(score, dtype=np.float64)
    o = np.lexsort((y, -s, feed_id))
    f, yy = feed_id[o], y[o]
    start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    sizes = np.diff(np.r_[start, len(f)])
    rank = np.arange(len(f)) - np.repeat(start, sizes)
    disc = 1.0 / np.log2(rank + 2)
    if k is not None:
        disc = np.where(rank < k, disc, 0.0)
    dcg = np.add.reduceat(yy * disc, start)
    yi = y[np.lexsort((-y, feed_id))]
    idcg = np.add.reduceat(yi * disc, start)
    return f[start], np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1), 1.0)


def all_ndcg(feed_id, target, score):
    return {"ndcg": ndcg(feed_id, target, score), "ndcg@30": ndcg(feed_id, target, score, 30), "ndcg@10": ndcg(feed_id, target, score, 10)}


if __name__ == "__main__":
    # самопроверка на игрушечном примере
    f = np.array([1, 1, 1, 2, 2, 2])
    y = np.array([0, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.5, 0.1, 1, 2, 3])
    # лента 1: позитив на 2-м месте -> 1/log2(3) = 0.6309; лента 2 без позитивов -> 1
    print(ndcg(f, y, s), (1 / np.log2(3) + 1) / 2)
    # ничьи: все score равны -> позитив последним
    print(ndcg(np.array([1, 1, 1]), np.array([1, 0, 0]), np.zeros(3)), 1 / np.log2(4))
