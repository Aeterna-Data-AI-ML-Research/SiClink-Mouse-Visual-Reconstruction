"""Right-sized joint multi-mouse V1 twin (350k–600k params) with residual PSTH base + DoG readout."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.exp84_forward_v1_twin.v3_data import N_WINDOWS
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


class DWBlock(nn.Module):
    def __init__(self, c: int, drop: float = 0.15):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c, bias=False)
        self.pw1 = nn.Conv2d(c, 2 * c, 1, bias=False)
        self.pw2 = nn.Conv2d(2 * c, c, 1, bias=False)
        self.n1 = nn.GroupNorm(4, c)
        self.n2 = nn.GroupNorm(4, 2 * c)
        self.drop = nn.Dropout2d(drop)

    def forward(self, x):
        y = self.n1(self.dw(x))
        y = F.silu(self.n2(self.pw1(y)))
        y = self.drop(self.pw2(y))
        return x + y


class DivisiveNorm(nn.Module):
    def __init__(self, c: int, k: int = 5):
        super().__init__()
        self.pool = nn.AvgPool2d(k, stride=1, padding=k // 2)
        self.gain = nn.Parameter(torch.ones(1, c, 1, 1))
        self.eps = 0.1

    def forward(self, x):
        surround = self.pool(x.pow(2)).clamp_min(0)
        return x * self.gain / (surround + self.eps).sqrt()


class Junction1x1(nn.Module):
    """Gated 1×1 cross-orientation mixing."""

    def __init__(self, c: int):
        super().__init__()
        self.mix = nn.Conv2d(c, c, 1, bias=False)
        self.gate = nn.Conv2d(c, c, 1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, x):
        return x + torch.sigmoid(self.gate(x)) * self.mix(x)


class SlimCore(nn.Module):
    """3-stage depthwise core → 16×16 map."""

    def __init__(self, in_ch: int = 13, width: int = 96, drop: float = 0.15):
        super().__init__()
        w1 = width
        w2 = ((width + width // 2 + 7) // 8) * 8  # divisible by 8

        def gn(c):
            g = 8 if c % 8 == 0 else (4 if c % 4 == 0 else 1)
            return nn.GroupNorm(g, c)

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w1, 5, stride=2, padding=2, bias=False),
            gn(w1),
            nn.SiLU(),
        )
        self.s1 = nn.Sequential(DWBlock(w1, drop), DWBlock(w1, drop), DivisiveNorm(w1), Junction1x1(w1))
        self.down = nn.Sequential(
            nn.Conv2d(w1, w2, 3, stride=2, padding=1, bias=False),
            gn(w2),
            nn.SiLU(),
        )
        self.s2 = nn.Sequential(DWBlock(w2, drop), DWBlock(w2, drop), DivisiveNorm(w2), Junction1x1(w2))
        self.s3 = nn.Sequential(DWBlock(w2, drop), Junction1x1(w2))
        self.out_ch = w2

    def forward(self, x):
        h = self.stem(x)
        h = self.s1(h)
        h = self.down(h)
        h = self.s2(h)
        return self.s3(h)


class DoGReadout(nn.Module):
    """STA-init center-surround Gaussian readout → (B,U,W)."""

    def __init__(self, n_units: int, feat_ch: int, n_windows: int, map_hw: int = 16):
        super().__init__()
        self.n_units = n_units
        self.map_hw = map_hw
        self.n_windows = n_windows
        # params: xy as (x,y) in pre-tanh space
        self.xy = nn.Parameter(torch.zeros(n_units, 2))
        self.log_sig_c = nn.Parameter(torch.full((n_units,), 0.0))
        self.log_sig_s = nn.Parameter(torch.full((n_units,), 0.8))
        self.channel = nn.Parameter(torch.randn(n_units, feat_ch) * 0.02)
        self.temporal = nn.Parameter(torch.randn(n_units, n_windows) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_units, n_windows))

    def init_sta(self, peaks_yx: np.ndarray):
        y = (peaks_yx[:, 0] - 11) / 42.0
        x = (peaks_yx[:, 1] - 15) / 37.0
        x = np.clip(x, 0.02, 0.98) * 2 - 1
        y = np.clip(y, 0.02, 0.98) * 2 - 1
        x = np.arctanh(np.clip(x, -0.95, 0.95))
        y = np.arctanh(np.clip(y, -0.95, 0.95))
        with torch.no_grad():
            self.xy.copy_(torch.from_numpy(np.stack([x, y], 1).astype(np.float32)))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        ys = torch.linspace(-1, 1, H, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(-1, 1, W, device=feat.device, dtype=feat.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        cx = self.xy[:, 0].tanh().clamp(-0.98, 0.98)[:, None, None]
        cy = self.xy[:, 1].tanh().clamp(-0.98, 0.98)[:, None, None]
        sc = (F.softplus(self.log_sig_c) + 0.12).clamp(0.12, 1.2)[:, None, None]
        ss = (F.softplus(self.log_sig_s) + 0.35).clamp(0.35, 2.0)[:, None, None]
        gc = torch.exp(-0.5 * (((xx - cx) / sc) ** 2 + ((yy - cy) / sc) ** 2))
        gs = torch.exp(-0.5 * (((xx - cx) / ss) ** 2 + ((yy - cy) / ss) ** 2))
        g = (gc - 0.35 * gs).clamp_min(0)
        g = g / (g.sum((-2, -1), keepdim=True) + 1e-8)
        spat = torch.einsum("bchw,uhw->buc", feat, g)
        pooled = (spat * self.channel[None]).sum(-1).clamp(-20, 20)
        raw = pooled[:, :, None] * self.temporal[None].tanh() + self.bias[None]
        return F.softplus(raw).clamp(1e-4, 50.0)


class JointTwinV3(nn.Module):
    def __init__(
        self,
        n_units: dict[str, int],
        n_sessions: dict[str, int],
        n_windows: int = N_WINDOWS,
        width: int = 96,
    ):
        super().__init__()
        self.mice = list(n_units)
        self.core = SlimCore(13, width=width, drop=0.15)
        self.readouts = nn.ModuleDict()
        self.sess_gain = nn.ModuleDict()
        # residual log base PSTH per (mouse, sess, unit, window)
        self.log_mu_base = nn.ParameterDict()
        for m, u in n_units.items():
            ro = DoGReadout(u, self.core.out_ch, n_windows)
            nn.init.zeros_(ro.bias)
            nn.init.zeros_(ro.temporal)
            self.readouts[m] = ro
            ns = n_sessions[m]
            self.sess_gain[m] = nn.Embedding(ns, u)
            nn.init.zeros_(self.sess_gain[m].weight)
            self.log_mu_base[m] = nn.Parameter(torch.full((ns, u, n_windows), -1.0))

    def init_base_rates(self, mouse: str, empiric: np.ndarray):
        """empiric (n_sess, U, W) mean rates → log_mu_base."""
        with torch.no_grad():
            self.log_mu_base[mouse].copy_(torch.from_numpy(np.log(np.maximum(empiric, 1e-3)).astype(np.float32)))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, x13: torch.Tensor) -> torch.Tensor:
        return self.core(x13)

    def rates_from_feat(
        self, feat: torch.Tensor, mouse: str, session_idx: torch.Tensor
    ) -> torch.Tensor:
        # Residual PSTH: empiric base * sess gain + glyph-dependent softplus rates
        delta = self.readouts[mouse](feat)
        base = F.softplus(self.log_mu_base[mouse][session_idx]) + 1e-4
        g = (F.softplus(self.sess_gain[mouse](session_idx)) + 0.25).clamp(0.25, 4.0)
        return (base * g[:, :, None] + delta).clamp(1e-4, 50.0)

    def forward(self, x13: torch.Tensor, mouse: str, session_idx: torch.Tensor) -> torch.Tensor:
        return self.rates_from_feat(self.encode(x13), mouse, session_idx)
