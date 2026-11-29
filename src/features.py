"""Построение признаков кандидатов на GPU.

Запуск:
    python -I src/features.py --split val
    python -I src/features.py --split test
    python -I src/features.py --split train --stride 32      # каждый 32-й part-файл (~16 файлов)

Результат: features/<split>/part-XXXXX.parquet, одна строка = (feed_id, item_id) + признаки.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
FEAT = ROOT / "features"
N_ET = 10  # типы событий 1..10
FLOATS = ["f1", "f2", "f3", "f4", "f5"]


def open_emb(split):
    meta = json.loads((DATA / split / "item_embeddings" / "data.meta").read_text())
    return np.memmap(DATA / split / "item_embeddings" / "data.memmap", dtype=meta["dtype"], mode="r",
                     shape=tuple(meta["shape"]), order=meta["order"])


def pad(flat, lens, fill):
    """flat (sum(lens), ...) -> (B, max(lens), ...), заполняя хвост значением fill."""
    lens = np.asarray(lens, dtype=np.int64)
    B = len(lens)
    L = max(int(lens.max()), 1)
    out = np.full((B, L) + flat.shape[1:], fill, dtype=flat.dtype)
    rows = np.repeat(np.arange(B), lens)
    cols = np.arange(len(flat)) - np.repeat(np.cumsum(lens) - lens, lens)
    out[rows, cols] = flat
    return out


def gather_emb(emb, idx):
    """int8 строки по индексам; -1 -> нули."""
    res = np.zeros((len(idx), 128), dtype=np.int8)
    ok = idx >= 0
    if ok.any():
        sel = idx[ok]
        order = np.argsort(sel)  # последовательное чтение memmap быстрее
        tmp = emb[sel[order]]
        res_ok = np.empty_like(tmp)
        res_ok[order] = tmp
        res[ok] = res_ok
    return res


@torch.no_grad()
def batch_features(dev, cand_e, cand_ok, cmask, cand_cat, hist_e, hist_ok, hmask, hist_et, hist_cat, user):
    """Все тензоры уже на dev. Возвращает dict имя -> (B, M) float32."""
    out = {}
    ce = cand_e.float()
    cn = F.normalize(ce, dim=-1)
    hn = F.normalize(hist_e.float(), dim=-1)
    u = user.float()
    un = F.normalize(u, dim=-1)
    out["u_dot"] = torch.einsum("bmd,bd->bm", ce, u) / 1e4
    out["u_cos"] = torch.einsum("bmd,bd->bm", cn, un)
    out["cand_norm"] = ce.norm(dim=-1) / 100

    hv = hmask & hist_ok  # валидные события с эмбеддингом
    S = torch.einsum("bmd,bhd->bmh", cn, hn)  # (B,M,H) косинусы
    neg = torch.finfo(S.dtype).min
    Sm = S.masked_fill(~hv[:, None, :], neg)
    nv = hv.sum(-1).clamp(min=1).float()[:, None]
    has = (hv.sum(-1) > 0)[:, None]
    nan = torch.tensor(float("nan"), device=dev)

    def safe_max(x, valid_any):
        m = x.max(-1).values
        return torch.where(valid_any, m, nan)

    out["h_max"] = safe_max(Sm, has)
    out["h_mean"] = torch.where(has, (S * hv[:, None, :]).sum(-1) / nv, nan)
    H = S.shape[-1]
    k = min(5, H)
    top = Sm.topk(k, dim=-1).values
    topv = torch.where(top > neg / 2, top, torch.zeros_like(top))
    cntk = (top > neg / 2).sum(-1).clamp(min=1)
    out["h_top5"] = torch.where(has, topv.sum(-1) / cntk, nan)
    for last in (8, 32, 64):
        hvl = hv.clone()
        hvl[:, last:] = False
        hasl = (hvl.sum(-1) > 0)[:, None]
        out[f"h_max_last{last}"] = safe_max(S.masked_fill(~hvl[:, None, :], neg), hasl)
    # взвешенное по свежести среднее
    w = torch.exp(-torch.arange(H, device=dev).float() / 32)[None, :] * hv
    out["h_recent_w"] = torch.where(has, (S * w[:, None, :]).sum(-1) / w.sum(-1, keepdim=True).clamp(min=1e-6), nan)
    # косинус с центроидом истории
    cent = F.normalize((hn * hv[..., None]).sum(1), dim=-1)
    out["h_centroid_cos"] = torch.where(has, torch.einsum("bmd,bd->bm", cn, cent), nan)

    # по типам событий
    same_cat = (cand_cat[:, :, None] == hist_cat[:, None, :]) & hmask[:, None, :] & (cand_cat[:, :, None] > 0)
    for e in range(1, N_ET + 1):
        he = hv & (hist_et == e)
        hase = (he.sum(-1) > 0)[:, None]
        out[f"h_max_et{e}"] = safe_max(S.masked_fill(~he[:, None, :], neg), hase)
        out[f"cat_cnt_et{e}"] = (same_cat & (hist_et == e)[:, None, :]).sum(-1).float()

    # категории
    nh = hmask.sum(-1).clamp(min=1).float()[:, None]
    out["cat_cnt"] = same_cat.sum(-1).float()
    out["cat_share"] = out["cat_cnt"] / nh
    out["cat_cnt_last20"] = same_cat[:, :, :20].sum(-1).float()
    first = torch.where(same_cat.any(-1), same_cat.float().argmax(-1).float(), torch.full_like(out["cat_cnt"], 999.0))
    out["cat_first_idx"] = first
    # максимум косинуса среди событий той же категории
    out["h_max_samecat"] = safe_max(S.masked_fill(~(same_cat & hv[:, None, :]), neg), (same_cat & hv[:, None, :]).any(-1))
    # доля категории кандидата среди кандидатов ленты
    feed_same = (cand_cat[:, :, None] == cand_cat[:, None, :]) & cmask[:, None, :]
    out["feed_cat_share"] = feed_same.sum(-1).float() / cmask.sum(-1, keepdim=True).float()
    # средний косинус кандидата к другим кандидатам (насколько "типичный" для ленты)
    CC = torch.einsum("bmd,bnd->bmn", cn, cn)
    out["feed_sim_mean"] = (CC * cmask[:, None, :]).sum(-1) / cmask.sum(-1, keepdim=True).float()
    # missing-эмбеддинг: обнуляем признаки похожести
    for kname in list(out):
        if kname.startswith(("u_", "h_", "feed_sim", "cand_norm")):
            out[kname] = torch.where(cand_ok, out[kname], nan)
    return out


def process_part(path, split, emb, dev, batch_feeds=192):
    cols = ["feed_id", "timestamp", "user_id", "category_id", *FLOATS, "item_id", "item_id__embedding_idx", "user_embedding",
            "history__item_id__embedding_idx", "history__event_type", "history__category_id", "history__event_source"]
    schema = pl.read_parquet_schema(path)
    extra = [c for c in ("target", "pos") if c in schema]
    df = pl.read_parquet(path, columns=cols + extra)
    df = df.with_columns(M=pl.col("item_id").list.len(), H=pl.col("history__item_id__embedding_idx").list.len()).sort("M")

    frames = []
    for s in range(0, len(df), batch_feeds):
        b = df.slice(s, batch_feeds)
        Ml = b["M"].to_numpy()
        Hl = b["H"].to_numpy()
        cidx = b["item_id__embedding_idx"].explode().to_numpy()
        hidx = b["history__item_id__embedding_idx"].explode().drop_nulls().to_numpy() if Hl.sum() else np.zeros(0, np.int32)
        ccat = b["category_id"].explode().to_numpy().astype(np.int16)
        het = b["history__event_type"].explode().drop_nulls().to_numpy().astype(np.int16) if Hl.sum() else np.zeros(0, np.int16)
        hcat = b["history__category_id"].explode().drop_nulls().to_numpy().astype(np.int16) if Hl.sum() else np.zeros(0, np.int16)

        T = lambda a: torch.from_numpy(a).to(dev, non_blocking=True)
        cand_e = T(pad(gather_emb(emb, cidx), Ml, 0))
        cand_ok = T(pad(cidx >= 0, Ml, False))
        cmask = T(pad(np.ones(len(cidx), bool), Ml, False))
        cand_cat = T(pad(ccat, Ml, -1))
        if Hl.sum():
            hist_e = T(pad(gather_emb(emb, hidx), Hl, 0))
            hist_ok = T(pad(hidx >= 0, Hl, False))
            hmask = T(pad(np.ones(len(hidx), bool), Hl, False))
            hist_et = T(pad(het, Hl, 0))
            hist_cat = T(pad(hcat, Hl, -2))
        else:
            B = len(b)
            hist_e = torch.zeros((B, 1, 128), dtype=torch.int8, device=dev)
            hist_ok = torch.zeros((B, 1), dtype=torch.bool, device=dev)
            hmask = hist_ok.clone()
            hist_et = torch.zeros((B, 1), dtype=torch.int16, device=dev)
            hist_cat = torch.full((B, 1), -2, dtype=torch.int16, device=dev)
        user = T(np.asarray(b["user_embedding"].to_list(), dtype=np.int8))
        feats = batch_features(dev, cand_e, cand_ok, cmask, cand_cat, hist_e, hist_ok, hmask, hist_et, hist_cat, user)
        m = cmask.cpu().numpy()
        cols_out = {k: v.cpu().numpy()[m].astype(np.float32) for k, v in feats.items()}
        base = b.select("feed_id", "timestamp", "M", "H", "category_id", *FLOATS, "item_id", "item_id__embedding_idx", *extra).explode(
            ["category_id", *FLOATS, "item_id", "item_id__embedding_idx", *extra])
        frames.append(base.with_columns(emb_missing=(pl.col("item_id__embedding_idx") < 0).cast(pl.Int8)).drop("item_id__embedding_idx")
                      .hstack(pl.DataFrame(cols_out)))
    res = pl.concat(frames)
    # внутриленточные признаки (ранги/нормировки) — главное для ранжирования
    rank_cols = [*FLOATS, "u_cos", "u_dot", "h_max", "h_top5", "h_centroid_cos", "h_recent_w", "h_max_samecat", "cat_cnt"]
    res = res.with_columns(
        [((pl.col(c).rank("average").over("feed_id") - 1) / (pl.col("M") - 1).clip(1)).cast(pl.Float32).alias(f"{c}_rk") for c in rank_cols]
        + [(pl.col(c) - pl.col(c).mean().over("feed_id")).cast(pl.Float32).alias(f"{c}_dm") for c in [*FLOATS, "u_cos", "h_max", "h_top5"]]
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch", type=int, default=192)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb = open_emb(a.split)
    files = sorted((DATA / a.split / "impressions").glob("*.parquet"))[a.offset::a.stride]
    out_dir = FEAT / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, f in enumerate(files):
        dst = out_dir / f"part-{f.name.split('-')[1]}.parquet"
        if dst.exists():
            continue
        res = process_part(f, a.split, emb, dev, a.batch)
        res.write_parquet(dst, compression="zstd")
        print(f"[{a.split}] {i + 1}/{len(files)} {f.name[:10]} rows={len(res)} t={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
