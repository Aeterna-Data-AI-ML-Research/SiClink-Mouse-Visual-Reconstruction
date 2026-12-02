"""Shared multi-mouse 2D visual core + STA Gaussian readout (≥500k params)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

CROP_Y = slice(11, 54)
CROP_X = slice(15, 53)


class DWSepBlock(nn.Module):
    def __init__(self, c: int, drop: float = 0.05):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c, bias=False)
        self.pw1 = nn.Conv2d(c, 4 * c, 1, bias=False)
        self.pw2 = nn.Conv2d(4 * c, c, 1, bias=False)
        self.gn1 = nn.GroupNorm(8, c)
        self.gn2 = nn.GroupNorm(8, 4 * c)
        self.drop = nn.Dropout2d(drop)

    def forward(self, x):
        y = self.gn1(self.dw(x))
        y = F.silu(self.gn2(self.pw1(y)))
        y = self.drop(self.pw2(y))
        return x + y


class SharedVisualCore(nn.Module):
    """4-stage ConvNeXt-ish trunk; preserves 16×16 spatial map."""

    def __init__(self, in_ch: int = 13, widths=(64, 128, 192, 256), drop: float = 0.05):
        super().__init__()
        w0, w1, w2, w3 = widths
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w0, 5, stride=2, padding=2, bias=False),  # 32×32
            nn.GroupNorm(8, w0),
            nn.SiLU(),
        )
        self.s1 = nn.Sequential(DWSepBlock(w0, drop), DWSepBlock(w0, drop))
        self.down1 = nn.Sequential(
            nn.Conv2d(w0, w1, 3, stride=2, padding=1, bias=False),  # 16×16
            nn.GroupNorm(8, w1),
            nn.SiLU(),
        )
        self.s2 = nn.Sequential(DWSepBlock(w1, drop), DWSepBlock(w1, drop))
        self.s3 = nn.Sequential(
            nn.Conv2d(w1, w2, 1, bias=False),
            nn.GroupNorm(8, w2),
            nn.SiLU(),
            DWSepBlock(w2, drop),
            DWSepBlock(w2, drop),
        )
        self.s4 = nn.Sequential(
            nn.Conv2d(w2, w3, 1, bias=False),
            nn.GroupNorm(8, w3),
            nn.SiLU(),
            DWSepBlock(w3, drop),
            DWSepBlock(w3, drop),
        )
        self.out_ch = w3

    def forward(self, x):
        h = self.stem(x)
        h = self.s1(h)
        h = self.down1(h)
        h = self.s2(h)
        h = self.s3(h)
        return self.s4(h)  # (B, C, 16, 16)


class GaussianReadout(nn.Module):
    """Per-neuron STA-init 2D Gaussian × channel weights × temporal windows."""

    def __init__(self, n_units: int, feat_ch: int, n_windows: int, map_hw: int = 16):
        super().__init__()
        self.n_units = n_units
        self.feat_ch = feat_ch
        self.n_windows = n_windows
        self.map_hw = map_hw
        # xy in [-1,1], log_sigma
        self.xy = nn.Parameter(torch.zeros(n_units, 2))
        self.log_sigma = nn.Parameter(torch.full((n_units,), math.log(0.35)))
        self.channel = nn.Parameter(torch.randn(n_units, feat_ch) * 0.02)
        self.temporal = nn.Parameter(torch.randn(n_units, n_windows) * 0.02)
        self.bias = nn.Parameter(torch.full((n_units, n_windows), -1.0))

    def init_sta(self, xy01: np.ndarray, sigma: float = 0.35):
        """xy01: (U,2) in pixel coords of 64×64 → map to [-1,1] on crop."""
        y = (xy01[:, 0] - 11) / max(43 - 1, 1)
        x = (xy01[:, 1] - 15) / max(38 - 1, 1)
        y = np.clip(y, 0.02, 0.98) * 2 - 1
        x = np.clip(x, 0.02, 0.98) * 2 - 1
        # pre-tanh params so tanh(xy) ≈ target
        x = np.arctanh(np.clip(x, -0.95, 0.95))
        y = np.arctanh(np.clip(y, -0.95, 0.95))
        with torch.no_grad():
            self.xy.copy_(torch.from_numpy(np.stack([x, y], 1).astype(np.float32)))
            # softplus(log_sigma)+0.15 ≈ sigma → softplus(ls)=sigma-0.15
            target = max(sigma - 0.15, 0.05)
            self.log_sigma.fill_(math.log(math.expm1(target)))

    def spatial_weights(self, device, dtype) -> torch.Tensor:
        hw = self.map_hw
        ys = torch.linspace(-1, 1, hw, device=device, dtype=dtype)
        xs = torch.linspace(-1, 1, hw, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # (H,W)
        cx = self.xy[:, 0].tanh().clamp(-0.98, 0.98)[:, None, None]
        cy = self.xy[:, 1].tanh().clamp(-0.98, 0.98)[:, None, None]
        sig = (F.softplus(self.log_sigma) + 0.15).clamp(0.15, 1.5)[:, None, None]
        g = torch.exp(-0.5 * (((xx - cx) / sig) ** 2 + ((yy - cy) / sig) ** 2))
        g = g / (g.sum((-2, -1), keepdim=True) + 1e-8)
        return g  # (U,H,W)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """feat (B,C,H,W) → rates (B,U,T) softplus."""
        B, C, H, W = feat.shape
        assert H == self.map_hw and W == self.map_hw
        g = self.spatial_weights(feat.device, feat.dtype)  # U,H,W
        spat = torch.einsum("bchw,uhw->buc", feat, g)
        ch = spat * self.channel[None]  # B,U,C
        pooled = ch.sum(-1).clamp(-20, 20)  # B,U
        rates = pooled[:, :, None] * self.temporal[None].tanh() + self.bias[None]
        return F.softplus(rates).clamp(1e-4, 50.0)


class JointMultiMouseV1Twin(nn.Module):
    def __init__(
        self,
        n_units: dict[str, int],
        n_sessions: dict[str, int],
        n_windows: int = 7,
        widths=(64, 128, 192, 256),
    ):
        super().__init__()
        self.mice = list(n_units.keys())
        self.core = SharedVisualCore(13, widths=widths)
        self.readouts = nn.ModuleDict()
        self.sess_gain = nn.ModuleDict()
        self.sess_offset = nn.ModuleDict()
        for m, u in n_units.items():
            self.readouts[m] = GaussianReadout(u, self.core.out_ch, n_windows)
            ns = n_sessions[m]
            self.sess_gain[m] = nn.Embedding(ns, u)
            self.sess_offset[m] = nn.Embedding(ns, u)
            nn.init.zeros_(self.sess_gain[m].weight)
            nn.init.zeros_(self.sess_offset[m].weight)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x13: torch.Tensor, mouse: str, session_idx: torch.Tensor) -> torch.Tensor:
        feat = self.core(x13)
        base = self.readouts[mouse](feat)  # B,U,T
        g = (F.softplus(self.sess_gain[mouse](session_idx)) + 0.25).clamp(0.25, 4.0)
        b = self.sess_offset[mouse](session_idx)
        out = base * g[:, :, None] + F.softplus(b)[:, :, None] * 0.01
        return out.clamp(1e-4, 50.0)


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
