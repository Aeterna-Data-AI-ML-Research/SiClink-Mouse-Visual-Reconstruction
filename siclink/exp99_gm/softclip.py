"""Factorized OCF-SoftCLIP bi-encoder (spike 1D-conv + frozen/LoRA visual)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpikeEncoder(nn.Module):
    def __init__(self, n_units: int, n_temp: int = 8, embed=256, drop_unit=0.45):
        super().__init__()
        self.n_units = n_units
        self.temp_conv = nn.Conv1d(1, 8, kernel_size=5, padding=2)
        self.gate = nn.Sequential(nn.Linear(8 * n_temp, 64), nn.SiLU(), nn.Linear(64, 1), nn.Sigmoid())
        self.mlp = nn.Sequential(
            nn.LayerNorm(n_units * 8),
            nn.Linear(n_units * 8, 512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, embed),
        )
        self.drop_unit = drop_unit

    def forward(self, x, train=True):
        """x: (B,U,T) → (B,embed) L2."""
        B, U, T = x.shape
        h = self.temp_conv(x.reshape(B * U, 1, T)).reshape(B, U, 8, T)  # B,U,8,T
        flat_u = h.reshape(B, U, -1)
        g = self.gate(flat_u)  # B,U,1
        h = (h * g[..., None]).reshape(B, U, -1)  # B,U,8*T → wait we want U*8
        h = h.reshape(B, U, 8, T).mean(-1)  # B,U,8
        if train and self.drop_unit > 0:
            mask = (torch.rand(B, U, 1, device=x.device) > self.drop_unit).float()
            h = h * mask / max(1 - self.drop_unit, 0.05)
        z = self.mlp(h.reshape(B, -1))
        return F.normalize(z, dim=-1)


class VisualPool(nn.Module):
    """Pool ST-TwinV5 core features → 256-D (optionally LoRA on last linear)."""

    def __init__(self, feat_ch: int, embed=256, lora_rank=0):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(feat_ch, embed)
        self.lora_rank = lora_rank
        if lora_rank > 0:
            self.A = nn.Parameter(torch.randn(feat_ch, lora_rank) * 0.01)
            self.B = nn.Parameter(torch.zeros(lora_rank, embed))

    def forward(self, feat):
        h = self.pool(feat).flatten(1)
        z = self.proj(h)
        if self.lora_rank > 0:
            z = z + h @ self.A @ self.B
        return F.normalize(z, dim=-1)


def soft_ocf_infonce(sim, ocf_row, labels, tau=0.07, T_ocf=25.0, mix=0.3):
    """sim (B,G), ocf_row (B,G) in 0–100, labels (B,) gallery idx.
    L = 0.7*CE + 0.3*Soft-OCF CE.
    """
    logits = sim / tau
    ce = F.cross_entropy(logits, labels)
    q = F.softmax(ocf_row / T_ocf, dim=1)
    log_p = F.log_softmax(logits, dim=1)
    soft = -(q * log_p).sum(1).mean()
    return (1 - mix) * ce + mix * soft
