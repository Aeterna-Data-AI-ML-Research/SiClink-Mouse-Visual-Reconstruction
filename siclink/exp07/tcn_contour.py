"""Engine 3: Multi-scale 1D-TCN + vectorized spatial contour IoU scorer."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


class DilatedTCNBlock(nn.Module):
    def __init__(self, c: int, dilation: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation, groups=c),
            nn.Conv1d(c, c, 1),
            nn.GELU(),
            nn.GroupNorm(8, c),
        )

    def forward(self, x):
        return x + self.net(x)


class MultiScaleTCN(nn.Module):
    def __init__(self, n_units: int, t_bins: int = 50, d: int = 128):
        super().__init__()
        self.stem = nn.Conv1d(n_units, d, 1)
        self.blocks = nn.ModuleList([DilatedTCNBlock(d, 2**i) for i in range(4)])
        self.unit_attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(d, d)
        self.contour = nn.Sequential(
            nn.Linear(d, 256),
            nn.GELU(),
            nn.Linear(256, 12 * 32 * 32),
        )
        self.log_t = nn.Linear(1, d)

    def forward(self, x_ut: torch.Tensor, log_t: torch.Tensor | None = None):
        # x: (B,U,T) or (B,T,U)
        if x_ut.shape[1] != self.stem.in_channels:
            x_ut = x_ut.transpose(1, 2)
        h = self.stem(x_ut)
        if log_t is not None:
            h = h + self.log_t(log_t)[:, :, None]
        for b in self.blocks:
            h = b(h)
        # cross-unit attn over time-pooled units
        u = h.mean(-1).unsqueeze(1)  # (B,1,D) — global
        # treat channels as tokens after transpose
        tok = h.transpose(1, 2)  # (B,T,D)
        tok, _ = self.unit_attn(tok, tok, tok)
        emb = self.proj(tok.mean(1))
        contour = self.contour(emb).view(-1, 12, 32, 32)
        return emb, contour


@torch.no_grad()
def vectorized_contour_iou(
    pred_maps: torch.Tensor,
    bank_maps: torch.Tensor,
    *,
    max_shift: int = 2,
) -> torch.Tensor:
    """pred (N,12,32,32), bank (G,12,32,32) → (N,G) scores in [0,100]."""
    n, c, h, w = pred_maps.shape
    g = bank_maps.shape[0]
    a = F.normalize(pred_maps.reshape(n, -1), dim=1)
    best = torch.zeros(n, g, device=pred_maps.device)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            b = torch.roll(bank_maps, shifts=(dy, dx), dims=(-2, -1)).reshape(g, -1)
            b = F.normalize(b, dim=1)
            best = torch.maximum(best, (a @ b.T).clamp(0, 1) * 100)
    return best


def info_nce(emb: torch.Tensor, y: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Cosine-margin InfoNCE over batch classes."""
    z = F.normalize(emb, dim=1)
    logits = z @ z.T / temperature
    mask = (y[:, None] == y[None, :]).float()
    logits = logits - 1e9 * torch.eye(len(y), device=y.device)
    # positives mean
    pos = (logits * mask).sum(1) / mask.sum(1).clamp_min(1)
    neg = torch.logsumexp(logits, 1)
    return (neg - pos).mean()
