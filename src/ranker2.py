"""Ранкер v2: трансформер на ленту, история до 256 событий, для каждого кандидата — 16 самых похожих событий истории.

Устройство (свой код):
  история: токен пользователя + события (объявление, категория, тип, источник, давность) -> self-attention;
  кандидат: проекция вектора объявления + категория + числовые входы (f1..f5, косинусы к пользователю и истории);
  retrieval: каждый кандидат выбирает top-k самых похожих событий истории по косинусу и собирает их с гейтом;
  блоки: cross-attention кандидата к [пользователь; история] с косинусом в логитах внимания + self-attention между кандидатами;
  головы: основная (ранжирование) и вспомогательная (продовый порядок показа, только в train).
Лосс: listwise softmax по ленте; цель — клики, либо 0.5·клики + 0.5·softmax(учитель) (дистилляция).
Оптимизация: Muon для матриц скрытых слоёв + AdamW для остального; постоянный lr, затухание на последних 20% шагов.

    python -I src/ranker2.py --name r2_s8 --train train_s8_h256 --epochs 2
    python -I src/ranker2.py --name r2_full --train train_h256 --epochs 10 --data-device cuda --batch 128     # на H100/A100
"""
import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from nn_data import load  # noqa: E402
from protocol import report as proto_report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
NEG = -1e4


# ================================================================ данные
class Store:
    """Плоские массивы сплита в виде тензоров на выбранном устройстве; сборка батча — индексированием тензоров."""

    def __init__(self, D, device, h_use, use_cx=False):
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
        self.dev, self.h_use, self.n = device, h_use, len(D["feed_id"])
        self.c_off, self.h_off = t(D["c_off"].astype(np.int64, copy=False)), t(D["h_off"].astype(np.int64, copy=False))
        self.emb = t(D["emb"])
        self.c_emb, self.c_cat, self.c_f = t(D["c_emb"].astype(np.int32, copy=False)), t(D["c_cat"]), t(D["c_f"])
        self.c_y, self.c_pos = t(D["c_y"]), t(D["c_pos"])
        self.h_emb, self.h_cat, self.h_et, self.h_es = t(D["h_emb"].astype(np.int32, copy=False)), t(D["h_cat"]), t(D["h_et"]), t(D["h_es"])
        self.user = t(D["user"])
        self.teacher = None
        self.c_x = t(D["c_x"]) if use_cx and "c_x" in D else None
        self.c_len_np = np.diff(np.asarray(D["c_off"]))

    def batch(self, ids_np, out_dev):
        ids = torch.from_numpy(ids_np).to(self.dev)
        c0 = self.c_off[ids]
        cl = self.c_off[ids + 1] - c0
        M = int(cl.max())
        ar = torch.arange(M, device=self.dev)
        cm = ar[None, :] < cl[:, None]
        src = torch.where(cm, c0[:, None] + ar[None, :], torch.zeros_like(c0[:, None]))
        ce = torch.where(cm, self.c_emb[src], torch.full_like(src, -1, dtype=torch.int32))
        b = {"c_mask": cm, "c_ok": ce >= 0, "c_vec": self.emb[ce.clamp(min=0).long()], "c_cat": self.c_cat[src],
             "c_f": self.c_f[src], "c_y": self.c_y[src] * cm, "c_pos": self.c_pos[src], "user": self.user[ids]}
        if self.teacher is not None:
            b["teach"] = self.teacher[src]
        if self.c_x is not None:
            b["c_x"] = self.c_x[src]
        h0 = self.h_off[ids]
        hl = (self.h_off[ids + 1] - h0).clamp(max=self.h_use)
        H = max(int(hl.max()), 1)
        ar = torch.arange(H, device=self.dev)
        hm = ar[None, :] < hl[:, None]
        hs = torch.where(hm, h0[:, None] + ar[None, :], torch.zeros_like(h0[:, None]))
        if len(self.h_emb):
            he = torch.where(hm, self.h_emb[hs.clamp(max=len(self.h_emb) - 1)], torch.full_like(hs, -1, dtype=torch.int32))
            b.update(h_cat=self.h_cat[hs.clamp(max=len(self.h_emb) - 1)], h_et=self.h_et[hs.clamp(max=len(self.h_emb) - 1)],
                     h_es=self.h_es[hs.clamp(max=len(self.h_emb) - 1)])
        else:
            he = torch.full_like(hs, -1, dtype=torch.int32)
            z8 = torch.zeros_like(hs, dtype=torch.int8)
            b.update(h_cat=z8, h_et=z8, h_es=z8)
        b.update(h_mask=hm, h_ok=he >= 0, h_vec=self.emb[he.clamp(min=0).long()])
        return {k: v.to(out_dev, non_blocking=True) for k, v in b.items()}


def make_batches(store, feed_idx, batch_feeds, shuffle, seed, token_budget):
    """Ленты похожей длины — в один батч; на длинных лентах лент в батче меньше (бюджет токенов)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(feed_idx) if shuffle else np.asarray(feed_idx)
    lens = store.c_len_np[idx]
    out, chunk = [], batch_feeds * 32
    for s in range(0, len(idx), chunk):
        part = idx[s:s + chunk][np.argsort(lens[s:s + chunk], kind="stable")]
        plen = store.c_len_np[part]
        i = 0
        while i < len(part):
            j = min(i + batch_feeds, len(part))
            while j - i > 4 and plen[j - 1] * (j - i) > token_budget:
                j -= max(1, (j - i) // 8)
            out.append(part[i:j])
            i = j
    if shuffle:
        rng.shuffle(out)
    return out


def prefetch(store, batch_list, out_dev, depth=4):
    q = queue.Queue(depth)

    def work():
        for ids in batch_list:
            q.put((ids, store.batch(ids, out_dev)))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


# ================================================================ модель
class Attn(nn.Module):
    """Многоголовое внимание с аддитивным смещением логитов (косинус × обучаемый масштаб на голову)."""

    def __init__(self, d, heads, drop, with_bias):
        super().__init__()
        self.h, self.dh, self.drop = heads, d // heads, drop
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.bias_scale = nn.Parameter(torch.full((heads,), 4.0)) if with_bias else None

    def forward(self, x, mem, key_pad, cos=None):
        B, M, _ = x.shape
        K = mem.shape[1]
        q = self.q(x).view(B, M, self.h, self.dh).transpose(1, 2)
        k = self.k(mem).view(B, K, self.h, self.dh).transpose(1, 2)
        v = self.v(mem).view(B, K, self.h, self.dh).transpose(1, 2)
        mask = torch.zeros(B, 1, 1, K, device=x.device, dtype=q.dtype).masked_fill(key_pad[:, None, None, :], NEG)
        if cos is not None and self.bias_scale is not None:
            mask = mask + cos[:, None, :, :].to(q.dtype) * self.bias_scale.view(1, -1, 1, 1).to(q.dtype)
        else:
            mask = mask.expand(B, self.h, M, K)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, M, -1))


class FFN(nn.Module):
    def __init__(self, d, mult, drop):
        super().__init__()
        self.a, self.b, self.drop = nn.Linear(d, mult * d), nn.Linear(mult * d, d), nn.Dropout(drop)

    def forward(self, x):
        return self.b(self.drop(F.gelu(self.a(x))))


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross = Attn(d, heads, drop, with_bias=True)
        self.selfa = Attn(d, heads, drop, with_bias=False)
        self.ff = FFN(d, 2, drop)

    def forward(self, c, c_pad, u, mem, mem_pad, mem_cos):
        c = c + self.cross(self.n1(c), mem, mem_pad, mem_cos)
        cn = self.n2(c)
        keys = torch.cat([u[:, None, :], cn], 1)
        kpad = torch.cat([torch.zeros_like(c_pad[:, :1]), c_pad], 1)
        c = c + self.selfa(cn, keys, kpad)
        return c + self.ff(self.n3(c))


class Retrieval(nn.Module):
    """Каждый кандидат берёт top-k самых похожих событий истории и собирает их вниманием с гейтом."""

    def __init__(self, d, heads, k):
        super().__init__()
        self.k, self.h, self.dh = k, heads, d // heads
        self.n = nn.LayerNorm(d)
        self.q, self.kk, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.cos_w = nn.Parameter(torch.full((heads,), 4.0))
        self.gate = nn.Linear(2 * d, d)

    def forward(self, c, hist_tok, S):
        """c (B,M,d); hist_tok (B,H,d); S (B,M,H) косинусы, невалидные = -2."""
        B, M, _ = c.shape
        H = hist_tok.shape[1]
        k = min(self.k, H)
        top_s, top_i = S.topk(k, dim=-1)
        flat = (top_i + (torch.arange(B, device=c.device) * H)[:, None, None]).reshape(-1)
        tok = hist_tok.reshape(B * H, -1)[flat].view(B, M, k, -1)
        valid = top_s > -1.5
        cq = self.q(self.n(c)).view(B, M, self.h, self.dh)
        kk = self.kk(tok).view(B, M, k, self.h, self.dh)
        vv = self.v(tok).view(B, M, k, self.h, self.dh)
        logit = torch.einsum("bmhd,bmkhd->bmhk", cq, kk) / math.sqrt(self.dh) + top_s[:, :, None, :] * self.cos_w.view(1, 1, -1, 1)
        logit = logit.masked_fill(~valid[:, :, None, :], NEG)
        a = torch.softmax(logit.float(), -1).to(vv.dtype) * valid.any(-1)[:, :, None, None]
        r = torch.einsum("bmhk,bmkhd->bmhd", a, vv).reshape(B, M, -1)
        r = self.o(r)
        g = torch.sigmoid(self.gate(torch.cat([c, r], -1)))
        return c + g * r


class RetrievalDiff(nn.Module):
    """Пары «кандидат — одно из top-k похожих событий истории»: в небольшой MLP идёт разность их проекций (общий слой 128→p)
    плюс тип, источник и давность события и косинус — одно и то же прошлое действие по-разному влияет на похожих кандидатов.
    Есть «пустой» вариант выбора (ни одно событие не подходит); выход инициализирован нулём — на старте модель = контроль."""

    def __init__(self, d, k, h_use, p=64):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(128, p)
        self.et_embed, self.es_embed, self.rec_embed = nn.Embedding(16, p), nn.Embedding(32, p), nn.Embedding(h_use, p)
        self.mlp = nn.Sequential(nn.Linear(p + 1, d), nn.GELU(), nn.Linear(d, d))
        self.score = nn.Linear(d, 1)
        self.null = nn.Parameter(torch.zeros(1))
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cv, hv, S, b):
        B, M, _ = cv.shape
        H = hv.shape[1]
        k = min(self.k, H)
        top_s, top_i = S.topk(k, dim=-1)
        valid = top_s > -1.5
        flat = (top_i + (torch.arange(B, device=cv.device) * H)[:, None, None]).reshape(-1)
        kh = self.proj(hv).reshape(B * H, -1)[flat].view(B, M, k, -1)
        et = b["h_et"].long().clamp(0, 15).reshape(-1)[flat].view(B, M, k)
        es = b["h_es"].long().clamp(0, 31).reshape(-1)[flat].view(B, M, k)
        pair = (self.proj(cv)[:, :, None, :] - kh + self.et_embed(et) + self.es_embed(es)
                + self.rec_embed(top_i.clamp(max=self.rec_embed.num_embeddings - 1)))
        h = self.mlp(torch.cat([pair, top_s.clamp(min=-1)[..., None].to(pair.dtype)], -1))
        logit = self.score(h).squeeze(-1).float().masked_fill(~valid, NEG)
        logit = torch.cat([logit, self.null.float().expand(B, M, 1)], -1)  # последний вариант — «ничего не брать»
        w = torch.softmax(logit, -1)[..., :k].to(h.dtype)
        return self.out(torch.einsum("bmk,bmkd->bmd", w, h))


class Ranker2(nn.Module):
    def __init__(self, d=192, heads=4, blocks=2, hist_layers=1, topk=16, h_use=256, drop=0.1, n_num=12, dup=False, n_cx=0, pal=False,
                 ret_diff=False, feed_rel=False):
        super().__init__()
        self.h_use, self.dup, self.n_cx, self.feed_rel = h_use, dup, n_cx, feed_rel
        self.n_heads, self.p_drop = heads, drop
        if pal:  # поправка на позицию показа (только при обучении): logit = rel(x) + b(pos)
            self.pos_bias = nn.Embedding(301, 1)
            nn.init.zeros_(self.pos_bias.weight)
        n_num = n_num + (6 if dup else 0) + n_cx + (22 if feed_rel else 0)
        self.item = nn.Linear(128, d)
        self.user = nn.Linear(128, d)
        self.cat = nn.Embedding(64, d)
        self.et, self.es, self.rec = nn.Embedding(16, d), nn.Embedding(32, d), nn.Embedding(h_use, d)
        self.num = nn.Sequential(nn.Linear(n_num, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.hist_enc = nn.TransformerEncoder(layer, hist_layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.retr = Retrieval(d, heads, topk)
        self.rdiff = RetrievalDiff(d, topk, h_use) if ret_diff else None
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(blocks)])
        self.out_n = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.aux = nn.Linear(d, 1)

    def forward(self, b):
        e = self.embed(b)
        c, u, ht, S, cv, hv = e["c"], e["u"], e["ht"], e["S"], e["cv"], e["hv"]
        seq = torch.cat([u[:, None], ht], 1)
        mem_pad = torch.cat([torch.zeros_like(b["h_mask"][:, :1]), ~b["h_mask"]], 1)
        mem = self.hist_enc(seq, src_key_padding_mask=mem_pad)
        c = self.retr(c, mem[:, 1:], S)
        if self.rdiff is not None:
            c = c + self.rdiff(cv, hv, S, b)
        mem_cos = torch.cat([torch.zeros_like(S[:, :, :1]), S.clamp(min=-1)], -1)
        c_pad = ~b["c_mask"]
        for blk in self.blocks:
            c = blk(c, c_pad, u, mem, mem_pad, mem_cos)
        return self.heads(c)

    def heads(self, c):
        # выходные головы — строго в fp32: в bf16 близкие кандидаты получают одинаковый score (ничьи в 87% лент),
        # а метрика считает ничьи пессимистично (позитив ниже негативов) — так терялось ~0.002…0.04 NDCG
        with torch.autocast("cuda", enabled=False):
            z = self.out_n(c.float())
            return self.head(z).squeeze(-1), self.aux(z).squeeze(-1)

    def embed(self, b):
        """Признаки кандидатов (числовые, категория, вектор) и токены истории — общие для всех архитектур."""
        cv = F.normalize(b["c_vec"].float(), dim=-1)
        hv = F.normalize(b["h_vec"].float(), dim=-1)
        uv = F.normalize(b["user"].float(), dim=-1)
        hvalid = b["h_mask"] & b["h_ok"]
        S = torch.einsum("bmd,bhd->bmh", cv, hv).masked_fill(~hvalid[:, None, :], -2.0)
        has = hvalid.any(-1)[:, None].float()
        s_max = S.max(-1).values.clamp(min=-1) * has
        s_max8 = S[:, :, :8].max(-1).values.clamp(min=-1) * has
        s_mean = (S.clamp(min=-1) * hvalid[:, None, :]).sum(-1) / hvalid.sum(-1, keepdim=True).clamp(min=1)
        u_cos = torch.einsum("bmd,bd->bm", cv, uv)
        num = torch.cat([b["c_f"].float(), b["c_ok"].float()[..., None], u_cos[..., None], s_max[..., None], s_max8[..., None],
                         s_mean[..., None], has.expand_as(s_max)[..., None],
                         (b["c_vec"].float().norm(dim=-1) / 256)[..., None]], -1)
        if self.dup:  # почти-дубликаты внутри ленты: сколько их, насколько кандидат «лучший» среди них по f1/f5
            ok = b["c_mask"] & b["c_ok"]
            CC = torch.einsum("bmd,bnd->bmn", cv, cv)
            eye = torch.eye(CC.shape[1], dtype=torch.bool, device=CC.device)[None]
            CC = CC.masked_fill(~ok[:, None, :] | ~ok[:, :, None] | eye, -2.0)
            near = CC > 0.98
            f1, f5 = b["c_f"][..., 0].float(), b["c_f"][..., 4].float()
            best1 = torch.where(near, f1[:, None, :], torch.full_like(CC, -9.0)).max(-1).values
            best5 = torch.where(near, f5[:, None, :], torch.full_like(CC, -9.0)).max(-1).values
            anyn = near.any(-1)
            num = torch.cat([num, CC.max(-1).values.clamp(min=-1)[..., None], torch.log1p(near.sum(-1).float())[..., None],
                             torch.log1p((CC > 0.9).sum(-1).float())[..., None], torch.where(anyn, f1 - best1, 0.0)[..., None],
                             torch.where(anyn, f5 - best5, 0.0)[..., None], (s_max >= 0.99).float()[..., None]], -1)
        if self.n_cx:
            num = torch.cat([num, b["c_x"].float()], -1)
        if self.feed_rel:  # место и z-score f1..f5 среди кандидатов ленты; max косинуса к истории по типу действия; та же категория в истории
            cm = b["c_mask"]
            m = cm.float()[..., None]
            fx = b["c_f"].float()
            cnt = m.sum(1, keepdim=True).clamp(min=1)
            mu_f = (fx * m).sum(1, keepdim=True) / cnt
            sd_f = (((fx - mu_f) ** 2) * m).sum(1, keepdim=True).div(cnt).sqrt() + 1e-4
            fz = ((fx - mu_f) / sd_f).clamp(-6, 6) * m
            fr = ((fx[:, None, :, :] < fx[:, :, None, :]) & cm[:, None, :, None]).float().sum(2) / cnt
            et_h = b["h_et"].long()
            per = torch.stack([S.masked_fill((et_h != t)[:, None, :], -2.0).max(-1).values.clamp(min=-1) for t in range(1, 11)], -1)
            same = (b["c_cat"].long()[:, :, None] == b["h_cat"].long()[:, None, :]) & hvalid[:, None, :]
            ccnt = same.sum(-1).float()
            num = torch.cat([num, fz, fr, per, torch.log1p(ccnt)[..., None],
                             (ccnt / hvalid.sum(-1, keepdim=True).clamp(min=1).float())[..., None]], -1)
        c = self.item(cv) * b["c_ok"][..., None] + self.cat(b["c_cat"].long().clamp(0, 63)) + self.num(num)
        u = self.user(uv)
        H = b["h_vec"].shape[1]
        ht = (self.item(hv) * b["h_ok"][..., None] + self.cat(b["h_cat"].long().clamp(0, 63)) + self.et(b["h_et"].long().clamp(0, 15))
              + self.es(b["h_es"].long().clamp(0, 31)) + self.rec(torch.arange(H, device=cv.device).clamp(max=self.h_use - 1))[None])
        return {"c": c, "u": u, "ht": ht, "S": S, "cv": cv, "hv": hv}


class HSTULayer(nn.Module):
    """Слой HSTU: U, V, Q, K = SiLU(Linear(LN(x))); внимание без softmax — SiLU(QK^T/√d + смещение по давности ключа),
    нормированное на число доступных ключей; выход Linear(LN(A·V) ⊙ U) в остаток."""

    def __init__(self, d, heads, drop, n_buckets=40):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.uvqk = nn.Linear(d, 4 * d)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        self.rab = nn.Parameter(torch.zeros(heads, n_buckets))

    def forward(self, x, allowed, kb, n_keys):
        B, L, d = x.shape
        u, v, q, k = F.silu(self.uvqk(self.n1(x))).chunk(4, -1)
        q = q.view(B, L, self.h, self.dh).transpose(1, 2)
        k = k.view(B, L, self.h, self.dh).transpose(1, 2)
        v = v.view(B, L, self.h, self.dh).transpose(1, 2)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh) + self.rab[:, kb].permute(1, 0, 2)[:, :, None, :].to(q.dtype)
        a = F.silu(s) * allowed[:, None].to(s.dtype) / n_keys[:, None].to(s.dtype)
        o = (a @ v).transpose(1, 2).reshape(B, L, d)
        return x + self.drop(self.o(self.n2(o) * u))


class HSTURanker(Ranker2):
    """Ранжирование кандидатов в духе HSTU: последовательность [пользователь, история (от новых к старым), кандидаты];
    контекст (пользователь + история) видит весь контекст, каждый кандидат — контекст и себя (не другие кандидаты:
    нет зависимости от случайного состава/порядка ленты). Входные признаки — те же, что у Ranker2."""

    def __init__(self, *args, hstu_layers=4, **kw):
        super().__init__(*args, **kw)
        del self.hist_enc, self.retr, self.blocks
        self.rdiff = None
        self.layers = nn.ModuleList([HSTULayer(self.out_n.normalized_shape[0], self.n_heads, self.p_drop) for _ in range(hstu_layers)])

    def forward(self, b):
        e = self.embed(b)
        c, u, ht = e["c"], e["u"], e["ht"]
        B, M, _ = c.shape
        H = ht.shape[1]
        x = torch.cat([u[:, None], ht, c], 1)
        L = 1 + H + M
        key_ok = torch.cat([torch.ones_like(b["h_mask"][:, :1]), b["h_mask"], b["c_mask"]], 1)
        is_ctx = torch.arange(L, device=x.device) < 1 + H
        eye = torch.eye(L, dtype=torch.bool, device=x.device)
        allowed = (is_ctx[None, None, :] & key_ok[:, None, :]) | (eye[None] & key_ok[:, :, None])
        n_keys = allowed.sum(-1, keepdim=True).clamp(min=1).float()
        hb = 1 + (torch.log2(torch.arange(H, device=x.device).float() + 1) * 4).long().clamp(max=32)
        kb = torch.cat([torch.zeros(1, dtype=torch.long, device=x.device), hb,
                        torch.full((M,), 34, dtype=torch.long, device=x.device)])[None].expand(B, L)
        for lyr in self.layers:
            x = lyr(x, allowed, kb, n_keys)
        return self.heads(x[:, 1 + H:])


class HLLMRanker(Ranker2):
    """Пользовательский энкодер в архитектуре LLaMA 1.1B (предобученный на чужих последовательностях или случайный)
    поверх последних hllm_hist событий истории: векторы событий → обучаемая проекция 128→2048 (масштаб как у эмбеддингов
    токенов) + тип и источник события; вектор пользователя = состояние после последнего события. Кандидат — те же признаки,
    что у Ranker2; скор = голова по [кандидат, пользователь, их произведение]. Схема оценки одинакова для обеих инициализаций."""

    def __init__(self, *args, hllm_init="random", hllm_ckpt=None, hllm_hist=64, **kw):
        super().__init__(*args, **kw)
        from hllm_user import UserLLM, load_user_llm
        d = self.out_n.normalized_shape[0]
        del self.hist_enc, self.retr, self.blocks
        self.rdiff = None
        import os
        self.llm = UserLLM(256, 2, 4, 2, 512) if os.environ.get("HLLM_TINY") else UserLLM()  # HLLM_TINY — только для локальной проверки кода
        tok_rms = 0.016
        if hllm_init == "pretrained":
            sd, tok_rms = load_user_llm(hllm_ckpt)
            missing, unexpected = self.llm.load_state_dict(sd, strict=False)
            assert not missing and not unexpected, (missing[:3], unexpected[:3])
        self.register_buffer("tok_rms", torch.tensor(float(tok_rms)))
        self.hllm_hist = hllm_hist
        D = self.llm.d
        self.l_in = nn.Linear(128, D)
        self.l_et_embed, self.l_es_embed = nn.Embedding(16, D), nn.Embedding(32, D)
        nn.init.zeros_(self.l_et_embed.weight)
        nn.init.zeros_(self.l_es_embed.weight)
        self.u_out = nn.Linear(D, d)
        self.mix = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, b):
        e = self.embed(b)
        c, hv = e["c"], e["hv"]
        B = c.shape[0]
        T = min(self.hllm_hist, hv.shape[1])
        nb = b["h_mask"][:, :T].sum(-1)
        ar = torch.arange(T, device=c.device)
        valid = ar[None] < nb[:, None]
        src = (nb[:, None] - 1 - ar[None]).clamp(min=0)  # хронологически: позиция j = событие (n-1-j) от новых
        xh = torch.gather(hv[:, :T], 1, src[..., None].expand(-1, -1, hv.shape[-1]))
        et = torch.gather(b["h_et"][:, :T].long(), 1, src).clamp(0, 15)
        es = torch.gather(b["h_es"][:, :T].long(), 1, src).clamp(0, 31)
        x = self.l_in(xh)
        x = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-8).to(x.dtype) * self.tok_rms.to(x.dtype)
        x = (x + self.l_et_embed(et) + self.l_es_embed(es)) * valid[..., None]
        hs = self.llm(x, valid)
        last = hs[torch.arange(B, device=c.device), (nb - 1).clamp(min=0)] * (nb > 0)[:, None]
        u = self.u_out(last)[:, None, :].expand_as(c)
        return self.heads(c + self.mix(torch.cat([c, u, c * u], -1)))


def build_model(args, n_cx):
    """Модель по словарю аргументов прогона (report.json / args.json) — для переоценки, дообучения и диагностики."""
    g = args.get
    kw = dict(dup=g("dup", False), n_cx=n_cx, pal=g("pal", False), ret_diff=g("ret_diff", False), feed_rel=g("feed_rel", False))
    pos = (g("d", 192), g("heads", 4), g("blocks", 2), g("hist_layers", 1), g("topk", 16), g("hist", 256), g("drop", 0.1))
    if g("arch", "ranker") == "hstu":
        return HSTURanker(*pos, hstu_layers=g("hstu_layers", 4), **kw)
    if g("arch", "ranker") == "hllm":
        return HLLMRanker(*pos, hllm_init=g("hllm_init", "random"), hllm_ckpt=g("hllm_ckpt"), hllm_hist=g("hllm_hist", 64), **kw)
    return Ranker2(*pos, **kw)


# ================================================================ оптимизация
def newton_schulz(G, steps=5):
    a, b_, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    tr = X.size(0) > X.size(1)
    if tr:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b_ * A + c * A @ A) @ X
    return X.T if tr else X


class Muon(torch.optim.Optimizer):
    """Muon: моментум + ортогонализация обновления матрицы (Newton–Schulz)."""

    def __init__(self, params, lr=0.02, momentum=0.95, wd=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st.setdefault("buf", torch.zeros_like(p.grad))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = newton_schulz(p.grad.add(buf, alpha=g["momentum"]))
                if g["wd"]:
                    p.mul_(1 - g["lr"] * g["wd"])
                p.add_(upd.to(p.dtype), alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)


def split_params(model):
    muon, adam = [], []
    for name, p in model.named_parameters():
        if (p.ndim == 2 and not name.startswith(("head.", "aux.", "cat.", "et.", "es.", "rec.", "pos_bias.", "llm.")) and "embed" not in name
                and not name.startswith("rdiff.score") and not name.endswith(".rab")):
            muon.append(p)
        else:
            adam.append(p)
    return muon, adam


# ================================================================ лосс и инференс
def listwise(logits, target, mask):
    z = logits.float().masked_fill(~mask, float("-inf"))
    logp = F.log_softmax(z, -1).masked_fill(~mask, 0.0)
    return -(target * logp).sum(-1)


def targets(b, teacher_w, aux_tau):
    y = b["c_y"].float()
    ny = y.sum(-1, keepdim=True)
    keep = ny.squeeze(-1) > 0
    t = y / ny.clamp(min=1)
    if teacher_w > 0 and "teach" in b:
        tt = torch.softmax(b["teach"].float().masked_fill(~b["c_mask"], float("-inf")), -1)
        t = (1 - teacher_w) * t + teacher_w * tt
    pos = b["c_pos"].float()
    ta = torch.exp(-pos / aux_tau).masked_fill(~b["c_mask"], 0.0)
    ta = ta / ta.sum(-1, keepdim=True).clamp(min=1e-9)
    return t, keep, ta


def match_logw(b, mix, tau):
    """log-веса негативов в softmax клик-лосса: (1-mix) равномерно + mix пропорционально близости к позиции ближайшей покупки.
    Средний вес негатива = 1 (масштаб лосса сохраняется), у покупок вес 1."""
    pos, y, m = b["c_pos"].float(), b["c_y"] > 0, b["c_mask"]
    pp = torch.where(y, pos, torch.full_like(pos, 1e4))
    d = (pos.unsqueeze(-1) - pp.unsqueeze(-2)).abs().amin(-1)
    neg = (~y) & m
    near = torch.exp(-d / tau) * neg
    nneg = neg.sum(-1, keepdim=True).clamp(min=1).float()
    w = (1 - mix) + mix * nneg * near / near.sum(-1, keepdim=True).clamp(min=1e-9)
    return torch.where(neg, torch.log(w.clamp(min=1e-6)), torch.zeros_like(w))


def approx_ndcg_loss(s, y, mask, tau=1.0):
    """1 - ApproxNDCG: ранг кандидата заменён гладкой суммой сигмоид попарных разностей score."""
    s = s.float().masked_fill(~mask, -1e4)
    y = y.float() * mask
    P = torch.sigmoid((s[:, None, :] - s[:, :, None]) / tau) * mask[:, None, :]  # [b, i, j]: j выше i
    P = P * (1 - torch.eye(s.shape[1], device=s.device))[None]
    rank = 1.0 + P.sum(-1)
    dcg = (y / torch.log2(1.0 + rank)).sum(-1)
    npos = y.sum(-1)
    k = torch.arange(s.shape[1], device=s.device, dtype=torch.float32)
    idcg = ((k[None, :] < npos[:, None]).float() / torch.log2(k + 2.0)[None, :]).sum(-1)
    keep = npos > 0
    return (1.0 - dcg[keep] / idcg[keep]).mean()


@torch.no_grad()
def predict(model, store, out_dev, amp_dtype, batch_feeds, token_budget):
    model.eval()
    scores = np.zeros(int(store.c_len_np.sum()), np.float32)
    c_off = np.r_[0, np.cumsum(store.c_len_np)]
    for ids, b in prefetch(store, make_batches(store, np.arange(store.n), batch_feeds, False, 0, token_budget), out_dev):
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            s, _ = model(b)
        m = b["c_mask"].cpu().numpy()
        cl = store.c_len_np[ids]
        dst = np.repeat(c_off[ids], cl) + (np.arange(cl.sum()) - np.repeat(np.cumsum(cl) - cl, cl))
        scores[dst] = s.float().cpu().numpy()[m]
    model.train()
    return scores


def keys(D):
    cl = np.diff(D["c_off"])
    return pl.DataFrame({"feed_id": np.repeat(D["feed_id"], cl), "item_id": D["c_item"], "ts": np.repeat(D["ts"], cl), "target": D["c_y"]})


# ================================================================ обучение
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", default="train_s8_h256")
    ap.add_argument("--val", default="val_h256")
    ap.add_argument("--test", default="test_h256")
    ap.add_argument("--data-device", default="cpu", help="cpu или cuda: где держать train (на H100/A100 — cuda)")
    ap.add_argument("--arch", choices=["ranker", "hstu", "hllm"], default="ranker",
                    help="ranker — Ranker2; hstu — HSTU-ранжирование кандидатов; hllm — пользовательский энкодер LLaMA 1.1B")
    ap.add_argument("--hllm-init", choices=["random", "pretrained"], default="random")
    ap.add_argument("--hllm-ckpt", default="/workspace/hf/hllm/pytorch_model.bin")
    ap.add_argument("--hllm-hist", type=int, default=64)
    ap.add_argument("--lr-llm", type=float, default=5e-5, help="lr AdamW для слоёв энкодера LLaMA")
    ap.add_argument("--hstu-layers", type=int, default=4)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--hist-layers", type=int, default=1)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--hist", type=int, default=256)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--dup", action="store_true", help="признаки почти-дубликатов внутри ленты")
    ap.add_argument("--pal", action="store_true", help="поправка на позицию показа в train: logit = rel + b(pos), на инференсе только rel")
    ap.add_argument("--cx", action="store_true", help="готовые признаки популярности nn_cache/*/c_x.npy (src/pop_feats.py)")
    ap.add_argument("--cx-file", default=None, help="другой вариант популярности: nn_cache/<split>/alt/<имя>.npy (например c_x_causal3)")
    ap.add_argument("--cx-cols", nargs="*", type=int, default=None,
                    help="оставить только эти столбцы популярности (ослабленная популярность), например 5")
    ap.add_argument("--extra-c", nargs="*", default=None,
                    help="доп. признаки кандидатов nn_cache/<split>/alt/<имя>.npy, дописываются к популярности (нужен --cx), например c_traj")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=64, help="лент в батче")
    ap.add_argument("--tokens", type=int, default=6000, help="максимум кандидатов (с паддингом) в батче")
    ap.add_argument("--lr-adam", type=float, default=1e-3)
    ap.add_argument("--lr-muon", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--cooldown", type=float, default=0.2, help="доля шагов в конце с линейным затуханием lr до 0")
    ap.add_argument("--aux-w0", type=float, default=0.5)
    ap.add_argument("--aux-w1", type=float, default=0.1)
    ap.add_argument("--aux-tau", type=float, default=20.0)
    ap.add_argument("--teacher", default=None, help="run, чьи логиты на train (train_logits.npy) — учитель")
    ap.add_argument("--teacher-w", type=float, default=0.5)
    ap.add_argument("--evals", type=int, default=6, help="сколько раз за обучение оценивать val")
    ap.add_argument("--ema", type=float, default=0.0, help=">0: экспоненциальное среднее весов (например 0.999); оценка и сохранение по EMA")
    ap.add_argument("--approx-w", type=float, default=0.0, help="вес добавки ApproxNDCG к listwise-лоссу")
    ap.add_argument("--approx-tau", type=float, default=1.0)
    ap.add_argument("--crop", type=float, default=0.0, help="аугментация: доля негативов, случайно убираемых из ленты при обучении")
    ap.add_argument("--ls", type=float, default=0.0, help="сглаживание целевого распределения по кандидатам ленты")
    ap.add_argument("--match-mix", type=float, default=0.0,
                    help="доля массы негативов, переносимая к позициям рядом с покупкой (негативы, сопоставленные по позиции); 0 — выкл.")
    ap.add_argument("--match-tau", type=float, default=6.0, help="масштаб близости по позиции: вес exp(-|pos - pos_покупки| / tau)")
    ap.add_argument("--feed-norm", action="store_true",
                    help="одинаковый вес каждой ленты: сумма лоссов по лентам / среднее число лент на шаг (а не среднее по батчу)")
    ap.add_argument("--aux-sched", choices=["linear", "cool"], default="linear",
                    help="linear: вес aux линейно aux-w0→aux-w1 за всё обучение; cool: aux-w0 до затухания lr, затем к aux-w1")
    ap.add_argument("--aux-mask-contig", action="store_true",
                    help="aux-голова не учится на лентах без пропусков в позициях (похожи на случайный порядок показа)")
    ap.add_argument("--ret-diff", action="store_true", help="поиск по истории с разностью векторов кандидата и события (RetrievalDiff)")
    ap.add_argument("--feed-rel", action="store_true", help="относительные признаки внутри ленты и сходство с историей по типам действий")
    ap.add_argument("--dump-train", action="store_true", help="после обучения сохранить логиты на всём train (для учителя)")
    ap.add_argument("--max-feeds", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    cap = torch.cuda.get_device_capability()
    amp_dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    from runlog import snapshot
    snapshot(out, a)  # копия кода и версий — для воспроизведения решения
    t0 = time.time()
    log = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        log.append(s)
        print(s, flush=True)
        (out / "train.log").write_text("\n".join(log), encoding="utf-8")

    V = load(a.val, cx_file=a.cx_file, extra=a.extra_c, cx_cols=a.cx_cols)
    kv = keys(V)
    fv, yv, tv = kv["feed_id"].to_numpy(), kv["target"].to_numpy(), kv["ts"].to_numpy()
    vstore = Store(V, torch.device("cpu"), a.hist, a.cx)
    Tr = load(a.train, mmap=a.data_device != "cpu", cx_file=a.cx_file, extra=a.extra_c, cx_cols=a.cx_cols)
    tstore = Store(Tr, torch.device(a.data_device), a.hist, a.cx)
    if a.teacher:
        tstore.teacher = torch.from_numpy(np.load(RUNS / a.teacher / "train_logits.npy")).to(tstore.dev)
    tr_idx = np.arange(tstore.n)[: a.max_feeds or None]
    say(f"train feeds={len(tr_idx)} cands={int(tstore.c_len_np.sum())} data on {a.data_device}; val feeds={vstore.n}; amp={amp_dtype}")

    n_cx = int(tstore.c_x.shape[1]) if tstore.c_x is not None else 0
    model = build_model(vars(a), n_cx).to(dev)
    mu, ad = split_params(model)
    opt_m = Muon(mu, lr=a.lr_muon, wd=a.wd)
    llm_ids = {id(p) for n, p in model.named_parameters() if n.startswith("llm.")}
    groups = [{"params": [p for p in ad if id(p) not in llm_ids], "base_lr": a.lr_adam}]
    if llm_ids:  # энкодер LLaMA — своим lr
        groups.append({"params": [p for p in ad if id(p) in llm_ids], "base_lr": a.lr_llm})
    opt_a = torch.optim.AdamW(groups, lr=a.lr_adam, weight_decay=a.wd)
    say(f"params={sum(p.numel() for p in model.parameters()):,} (muon {sum(p.numel() for p in mu):,})")
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    steps_per_epoch = len(make_batches(tstore, tr_idx, a.batch, True, 0, a.tokens))
    total = int(steps_per_epoch * a.epochs)
    warm = max(50, total // 100)
    cool_from = int(total * (1 - a.cooldown))
    lr_mult = lambda s: min(1.0, (s + 1) / warm) * (1.0 if s < cool_from else max(0.0, (total - s) / max(1, total - cool_from)))  # noqa: E731
    eval_at = set(int(total * (i + 1) / a.evals) for i in range(a.evals))
    f_ref = len(tr_idx) / max(1, steps_per_epoch)  # среднее число лент на шаг — знаменатель для --feed-norm
    say(f"steps/epoch={steps_per_epoch} total={total} лент на шаг в среднем={f_ref:.1f}")
    step, best, run_loss, n_loss = 0, (-1.0, None), 0.0, 0
    ep = 0
    params = list(model.parameters())
    ema = [p.detach().clone().float() for p in params] if a.ema > 0 else None

    def swap_ema():
        """Меняет местами текущие веса и EMA (вызывать парами)."""
        with torch.no_grad():
            for p, e in zip(params, ema):
                tmp = p.detach().clone()
                p.copy_(e.to(p.dtype))
                e.copy_(tmp.float())
    while step < total:
        blist = make_batches(tstore, tr_idx, a.batch, True, a.seed * 1000 + ep, a.tokens)
        for ids, b in prefetch(tstore, blist, dev):
            mult = lr_mult(step)
            for g in opt_a.param_groups:
                g["lr"] = g.get("base_lr", a.lr_adam) * mult
            for g in opt_m.param_groups:
                g["lr"] = a.lr_muon * mult
            if a.crop > 0:  # убираем часть негативов: модель видит ленты разной длины и состава
                drop = (torch.rand(b["c_mask"].shape, device=dev) < a.crop) & (b["c_y"] == 0) & b["c_mask"]
                b["c_mask"] = b["c_mask"] & ~drop
                b["c_y"] = b["c_y"] * b["c_mask"]
            with torch.autocast("cuda", dtype=amp_dtype):
                s, sa = model(b)
            t, keep, ta = targets(b, a.teacher_w if a.teacher else 0.0, a.aux_tau)
            if a.ls > 0:
                cnt = b["c_mask"].sum(-1, keepdim=True).clamp(min=1).float()
                t = (1 - a.ls) * t + a.ls * b["c_mask"].float() / cnt
            if a.aux_sched == "cool":  # постоянный вес до затухания lr, затем линейно к aux-w1
                aux_w = a.aux_w0 + (a.aux_w1 - a.aux_w0) * max(0.0, (step - cool_from) / max(1, total - cool_from))
            else:
                aux_w = a.aux_w0 + (a.aux_w1 - a.aux_w0) * min(1.0, step / max(1, total))
            s_tr = s.float() + model.pos_bias(b["c_pos"].long().clamp(0, 300)).squeeze(-1) if a.pal else s
            if a.match_mix > 0:  # негативы рядом с покупкой по позиции весят больше: меньше учимся повторять порядок продового ранкера
                s_tr = s_tr.float() + match_logw(b, a.match_mix, a.match_tau)
            l_main = listwise(s_tr, t, b["c_mask"])
            l_aux = listwise(sa, ta, b["c_mask"])
            w_aux = torch.ones_like(l_aux)
            if a.aux_mask_contig:  # ленты без пропусков в позициях: порядок, похоже, случайный — продовый порядок там не учим
                pz = b["c_pos"].float()
                pmin = pz.masked_fill(~b["c_mask"], 1e9).amin(-1)
                pmax = pz.masked_fill(~b["c_mask"], -1.0).amax(-1)
                w_aux = 1.0 - ((pmin == 0) & (pmax == b["c_mask"].sum(-1).float() - 1)).float()
            if a.feed_norm:  # каждая лента весит одинаково, сколько бы лент ни поместилось в батч
                loss = (l_main * keep).sum() / f_ref + aux_w * (l_aux * w_aux).sum() / f_ref
            else:
                loss = l_main[keep].mean() + aux_w * (l_aux * w_aux).sum() / w_aux.sum().clamp(min=1)
            if a.approx_w > 0:
                loss = loss + a.approx_w * approx_ndcg_loss(s, b["c_y"], b["c_mask"], a.approx_tau)
            if not torch.isfinite(loss):
                opt_m.zero_grad(set_to_none=True)
                opt_a.zero_grad(set_to_none=True)
                step += 1
                continue
            opt_m.zero_grad(set_to_none=True)
            opt_a.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if scaler.is_enabled():
                # fp16: снимаем масштаб и с AdamW-, и с Muon-параметров ДО клиппинга
                scaler.unscale_(opt_a)
                inv = 1.0 / scaler.get_scale()
                for p in mu:
                    if p.grad is not None:
                        p.grad.mul_(inv)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler.is_enabled():
                if all(torch.isfinite(p.grad).all() for p in mu if p.grad is not None):
                    opt_m.step()
                scaler.step(opt_a)
                scaler.update()
            else:
                opt_m.step()
                opt_a.step()
            if ema is not None:
                dec = min(a.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for p, e in zip(params, ema):
                        e.mul_(dec).add_(p.detach().float(), alpha=1 - dec)
            run_loss += float(loss.detach())
            n_loss += 1
            step += 1
            if step in eval_at or step == total:
                if ema is not None:
                    swap_ema()
                pv = predict(model, vstore, dev, amp_dtype, a.batch, a.tokens)
                rep = proto_report(fv, yv, pv, tv)
                rep.update(step=step, epoch=round(step / steps_per_epoch, 2), loss=round(run_loss / max(n_loss, 1), 4),
                           minutes=round((time.time() - t0) / 60, 1))
                run_loss, n_loss = 0.0, 0
                say(json.dumps(rep))
                torch.save(model.state_dict(), out / f"model_step{step}.pt")  # чекпойнт каждой оценки — для переоценки и выбора
                np.save(out / f"val_pred_step{step}.npy", pv.astype(np.float32))  # val-скоры каждой оценки — для ансамбля чекпойнтов
                if rep["early"] > best[0]:
                    best = (rep["early"], rep)
                    torch.save(model.state_dict(), out / "model.pt")
                    kv.select("feed_id", "item_id").with_columns(pred=pl.Series(pv)).write_parquet(out / "val_pred.parquet")
                if ema is not None:
                    swap_ema()
            if step >= total:
                break
        ep += 1
    model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    Te = load(a.test, cx_file=a.cx_file, extra=a.extra_c, cx_cols=a.cx_cols)
    pt = predict(model, Store(Te, torch.device("cpu"), a.hist, a.cx), dev, amp_dtype, a.batch, a.tokens)
    keys(Te).select("feed_id", "item_id").with_columns(pred=pl.Series(pt)).write_parquet(out / "test_pred.parquet")
    if a.dump_train:
        tl = predict(model, tstore, dev, amp_dtype, a.batch, a.tokens)
        np.save(out / "train_logits.npy", tl.astype(np.float32))  # fp32: без потери точности у учителя
    (out / "report.json").write_text(json.dumps({"args": vars(a), "best": best[1], "minutes": round((time.time() - t0) / 60, 1)},
                                                indent=2, ensure_ascii=False), encoding="utf-8")
    say("BEST", json.dumps(best[1]))


if __name__ == "__main__":
    main()
