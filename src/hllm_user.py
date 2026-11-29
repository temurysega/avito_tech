"""Пользовательский энкодер в архитектуре LLaMA (1.1B: 22 слоя, 2048, GQA 32/4 головы, SwiGLU 5632) — своя реализация.

Веса можно взять из публичного чекпойнта (ключи user_llm.model.*) — проверяем, переносится ли выученная модель поведения
на векторы объявлений Avito. Вход — не токены, а векторы событий через обучаемую проекцию (см. HLLMRanker в ranker2.py).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


def rope_cache(T, hd, device, theta=10000.0):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    emb = torch.cat([f, f], -1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    a, b = x.chunk(2, -1)
    return torch.cat([-b, a], -1)


class Attention(nn.Module):
    def __init__(self, d, nh, nkv):
        super().__init__()
        self.nh, self.nkv, self.hd = nh, nkv, d // nh
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, nkv * self.hd, bias=False)
        self.v_proj = nn.Linear(d, nkv * self.hd, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, mask):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        c, s = cos[None, None].to(q.dtype), sin[None, None].to(q.dtype)
        q, k = q * c + rotate_half(q) * s, k * c + rotate_half(k) * s
        rep = self.nh // self.nkv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, d, inter):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(d, inter, bias=False), nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, d, nh, nkv, inter):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(d), RMSNorm(d)
        self.self_attn, self.mlp = Attention(d, nh, nkv), MLP(d, inter)

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class UserLLM(nn.Module):
    def __init__(self, d=2048, layers=22, nh=32, nkv=4, inter=5632):
        super().__init__()
        self.d, self.hd = d, d // nh
        self.layers = nn.ModuleList([Layer(d, nh, nkv, inter) for _ in range(layers)])
        self.norm = RMSNorm(d)

    def forward(self, x, valid):
        """x (B,T,d) хронологически с выравниванием влево (паддинг справа), valid (B,T) → скрытые состояния (B,T,d)."""
        B, T, _ = x.shape
        cos, sin = rope_cache(T, self.hd, x.device)
        ar = torch.arange(T, device=x.device)
        mask = (ar[None, :] <= ar[:, None])[None] & valid[:, None, :]
        mask = (mask | torch.eye(T, dtype=torch.bool, device=x.device)[None])[:, None]
        for lyr in self.layers:
            x = lyr(x, cos, sin, mask)
        return self.norm(x)


def load_user_llm(path):
    """Тензоры пользовательской части из чекпойнта (только тензоры — weights_only, без исполнения кода) и типичная RMS эмбеддингов токенов."""
    sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    pre = "user_llm.model."
    out = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre) and not k.startswith(pre + "embed_tokens")}
    emb = sd[pre + "embed_tokens.weight"].float()
    tok_rms = float(emb.pow(2).mean(-1).sqrt().mean())
    return out, tok_rms


def tok_rms_default():
    return 0.02 * math.sqrt(1.0)
