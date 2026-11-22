"""Engine 1: SpikeDenoiser-T20 — STA-splat + unit cross-attn conditional diffusion for Task1.

Trains only on high-SNR multi-trial pools T∈{12,16,20}. Falsify gates at ep 25/60.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDPMScheduler

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

CROP = (slice(11, 54), slice(15, 53))
DIFFUSION_STEPS = 32


def time_embedding(timesteps: torch.Tensor) -> torch.Tensor:
    frequencies = torch.exp(-math.log(10_000) * torch.arange(32, device=timesteps.device) / 32)
    angles = timesteps.float()[:, None] * frequencies[None]
    return torch.cat((angles.cos(), angles.sin()), dim=1)


class ResidualFiLM(nn.Module):
    def __init__(self, c_in, c_out, emb=192):
        super().__init__()
        self.n1 = nn.GroupNorm(8, c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.n2 = nn.GroupNorm(8, c_out)
        self.mod = nn.Linear(emb, 2 * c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.mod(F.silu(emb)).chunk(2, dim=1)
        h = self.n2(h) * (1 + s[:, :, None, None]) + b[:, :, None, None]
        return self.skip(x) + self.c2(F.silu(h))


class UnitCrossAttn(nn.Module):
    """Cross-attend spatial tokens to unit tokens."""

    def __init__(self, dim: int, n_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, spat: torch.Tensor, units: torch.Tensor):
        # spat (B,C,H,W), units (B,U,C)
        b, c, h, w = spat.shape
        q = spat.flatten(2).transpose(1, 2)  # (B,HW,C)
        out, _ = self.attn(self.norm(q), units, units)
        out = out.transpose(1, 2).reshape(b, c, h, w)
        return spat + out


class SpikeDenoiserT20(nn.Module):
    def __init__(self, n_units: int, width: int = 64):
        super().__init__()
        self.n_units = n_units
        self.time = nn.Sequential(nn.Linear(64, 192), nn.SiLU(), nn.Linear(192, 192))
        self.meta = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 192))  # log_T, mouse, …
        self.unit_enc = nn.Sequential(nn.Linear(50 + 2, 128), nn.SiLU(), nn.Linear(128, width))
        self.sta_proj = nn.Conv2d(1, width // 2, 3, padding=1)
        self.in_conv = nn.Conv2d(1 + width // 2, width, 3, padding=1)
        self.enc1 = ResidualFiLM(width, width)
        self.down1 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)
        self.enc2 = ResidualFiLM(width * 2, width * 2)
        self.attn32 = UnitCrossAttn(width * 2)
        self.down2 = nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1)
        self.mid1 = ResidualFiLM(width * 4, width * 4)
        self.attn16 = UnitCrossAttn(width * 4)
        self.mid2 = ResidualFiLM(width * 4, width * 4)
        self.up2 = nn.Conv2d(width * 4 + width * 2, width * 2, 3, padding=1)
        self.dec2 = ResidualFiLM(width * 2, width * 2)
        self.up1 = nn.Conv2d(width * 2 + width, width, 3, padding=1)
        self.dec1 = ResidualFiLM(width, width)
        self.out = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.null = nn.Parameter(torch.zeros(width))

    def forward(self, noisy, t, unit_feats, sta_map, meta, drop=None):
        # unit_feats (B,U,52), sta_map (B,1,64,64), meta (B,4)
        emb = self.time(time_embedding(t)) + self.meta(meta)
        units = self.unit_enc(unit_feats)  # (B,U,W)
        if drop is not None:
            units = torch.where(drop[:, None, None], self.null[None, None], units)
        spat = torch.cat([noisy, self.sta_proj(sta_map)], 1)
        h = self.in_conv(spat)
        h1 = self.enc1(h, emb)
        h2 = self.enc2(self.down1(h1), emb)
        h2 = self.attn32(h2, units)
        h3 = self.mid1(self.down2(h2), emb)
        h3 = self.attn16(h3, units)
        h3 = self.mid2(h3, emb)
        u = F.interpolate(h3, scale_factor=2, mode="nearest")
        u = self.dec2(self.up2(torch.cat([u, h2], 1)), emb)
        u = F.interpolate(u, scale_factor=2, mode="nearest")
        u = self.dec1(self.up1(torch.cat([u, h1], 1)), emb)
        return self.out(u)


def scheduler_vpred():
    return DDPMScheduler(
        num_train_timesteps=DIFFUSION_STEPS,
        beta_schedule="squaredcos_cap_v2",
        variance_type="fixed_small",
        prediction_type="v_prediction",
        clip_sample=True,
    )


@dataclass
class FalsifyGate:
    ep25_min: float = 16.0
    ep60_min: float = 21.5


def crisp_project(x01: torch.Tensor) -> torch.Tensor:
    """Hard {0,1} inside crop, zero outside; x in [-1,1] or [0,1]."""
    if x01.min() < -0.1:
        x01 = (x01 + 1) * 0.5
    y = (x01 >= 0.5).float()
    canvas = torch.zeros_like(y)
    canvas[:, :, CROP[0], CROP[1]] = y[:, :, CROP[0], CROP[1]]
    return canvas


@torch.no_grad()
def sample_k(
    model: SpikeDenoiserT20,
    sched: DDPMScheduler,
    unit_feats,
    sta_map,
    meta,
    *,
    k: int = 16,
    cfg: float = 1.5,
    generator=None,
) -> torch.Tensor:
    """Return K crisp binary samples (B*K,1,64,64) in {0,1}."""
    device = unit_feats.device
    b = unit_feats.shape[0]
    model.eval()
    imgs = []
    for ki in range(k):
        x = torch.randn(b, 1, 64, 64, device=device, generator=generator)
        for t in reversed(range(sched.config.num_train_timesteps)):
            ts = torch.full((b,), t, device=device, dtype=torch.long)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                v_c = model(x, ts, unit_feats, sta_map, meta, drop=None)
                v_u = model(x, ts, unit_feats, sta_map, meta, drop=torch.ones(b, dtype=torch.bool, device=device))
                v = v_u + cfg * (v_c - v_u)
            x = sched.step(v.float(), t, x, generator=generator).prev_sample
        imgs.append(crisp_project(x))
    return torch.cat(imgs, 0)  # (B*K,1,64,64)


def compute_sta_maps(rates: np.ndarray, glyph_ids: np.ndarray, bin_pics: np.ndarray, grid: int = 32) -> np.ndarray:
    from siclink.models.exp04_spatial import compute_sta_maps as _sta

    return _sta(rates, glyph_ids, bin_pics, grid=grid)
