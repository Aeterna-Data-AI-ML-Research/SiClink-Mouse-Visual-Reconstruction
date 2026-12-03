"""ST-TwinV5: multi-scale spatiotemporal visual→spikes twin with Base+Δ_session readout."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

N_TEMP = 8  # exp74 time_bank temporal bins ~40–250ms


class SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, max(c // r, 8)), nn.SiLU(), nn.Linear(max(c // r, 8), c), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)[:, :, None, None]


class DWBlock(nn.Module):
    def __init__(self, c, drop=0.05):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c, bias=False)
        self.pw1 = nn.Conv2d(c, 4 * c, 1, bias=False)
        self.pw2 = nn.Conv2d(4 * c, c, 1, bias=False)
        self.n1 = nn.GroupNorm(8, c)
        self.n2 = nn.GroupNorm(8, 4 * c)
        self.se = SE(c)
        self.drop = nn.Dropout2d(drop)

    def forward(self, x):
        y = self.n1(self.dw(x))
        y = F.silu(self.n2(self.pw1(y)))
        y = self.drop(self.pw2(y))
        return self.se(x + y)


class AntiAliasDown(nn.Module):
    """Blur then stride-2 — preserves stroke edges better than bare stride."""

    def __init__(self, cin, cout):
        super().__init__()
        self.blur = nn.AvgPool2d(3, stride=1, padding=1)
        self.conv = nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False)
        self.n = nn.GroupNorm(8, cout)

    def forward(self, x):
        return F.silu(self.n(self.conv(self.blur(x))))


class MultiScaleCore(nn.Module):
    """5-ch stem → pyramid 64/32/16 → concat at 32×32. NO destructive stride-4 stem."""

    def __init__(self, in_ch=5, widths=(64, 96, 128, 192), drop=0.05):
        super().__init__()
        w0, w1, w2, w3 = widths
        self.stem = nn.Sequential(nn.Conv2d(in_ch, w0, 3, padding=1, bias=False), nn.GroupNorm(8, w0), nn.SiLU())
        self.b64 = nn.Sequential(DWBlock(w0, drop), DWBlock(w0, drop))
        self.d32 = AntiAliasDown(w0, w1)
        self.b32 = nn.Sequential(DWBlock(w1, drop), DWBlock(w1, drop))
        self.d16 = AntiAliasDown(w1, w2)
        self.b16 = nn.Sequential(DWBlock(w2, drop), DWBlock(w2, drop))
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(w0 + w1 + w2, w3, 1, bias=False),
            nn.GroupNorm(8, w3),
            nn.SiLU(),
            DWBlock(w3, drop),
        )
        self.out_ch = w3

    def forward(self, x):
        # x: (B,5,64,64)
        h64 = self.b64(self.stem(x))
        h32 = self.b32(self.d32(h64))
        h16 = self.b16(self.d16(h32))
        # concat at 32×32
        c64 = F.avg_pool2d(h64, 2)
        c16 = self.up(h16)
        return self.fuse(torch.cat([c64, h32, c16], 1))  # (B,C,32,32)


class BaseDeltaReadout(nn.Module):
    """Hierarchical Gaussian readout: shared Base + L2-heavy Δ_session."""

    def __init__(self, n_units: int, n_sessions: int, feat_ch: int, n_temp: int = N_TEMP, map_hw: int = 32):
        super().__init__()
        self.n_units = n_units
        self.n_sessions = n_sessions
        self.feat_ch = feat_ch
        self.n_temp = n_temp
        self.map_hw = map_hw
        # Base
        self.xy = nn.Parameter(torch.zeros(n_units, 2))
        self.log_sigma = nn.Parameter(torch.full((n_units,), math.log(0.4)))
        self.W_base = nn.Parameter(torch.randn(n_units, feat_ch, n_temp) * 0.02)
        self.b_base = nn.Parameter(torch.full((n_units, n_temp), -0.5))
        # Δ_session: (S, U, …)
        self.dxy = nn.Parameter(torch.zeros(n_sessions, n_units, 2))
        self.dW = nn.Parameter(torch.zeros(n_sessions, n_units, feat_ch, n_temp))
        self.db = nn.Parameter(torch.zeros(n_sessions, n_units, n_temp))

    def spatial(self, session: int | None, device, dtype):
        hw = self.map_hw
        ys = torch.linspace(-1, 1, hw, device=device, dtype=dtype)
        xs = torch.linspace(-1, 1, hw, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        xy = self.xy
        if session is not None:
            xy = xy + 0.15 * self.dxy[session].tanh()
        cx = xy[:, 0].tanh().clamp(-0.98, 0.98)[:, None, None]
        cy = xy[:, 1].tanh().clamp(-0.98, 0.98)[:, None, None]
        sig = (F.softplus(self.log_sigma) + 0.12).clamp(0.12, 1.8)[:, None, None]
        g = torch.exp(-0.5 * (((xx - cx) / sig) ** 2 + ((yy - cy) / sig) ** 2))
        return g / (g.sum((-2, -1), keepdim=True) + 1e-8)

    def forward(self, feat, session_idx: torch.Tensor, use_delta: bool = True):
        """feat (B,C,H,W), session_idx (B,) int → μ (B,U,T)."""
        B = feat.shape[0]
        # batch may mix sessions — loop unique
        out = feat.new_zeros(B, self.n_units, self.n_temp)
        for s in session_idx.unique().tolist():
            m = session_idx == s
            g = self.spatial(int(s) if use_delta else None, feat.device, feat.dtype)
            spat = torch.einsum("bchw,uhw->buc", feat[m], g)  # B',U,C
            W = self.W_base
            b = self.b_base
            if use_delta:
                W = W + 0.25 * self.dW[int(s)]
                b = b + self.db[int(s)]
            # (B',U,C) × (U,C,T) → (B',U,T)
            rates = torch.einsum("buc,uct->but", spat, W) + b[None]
            out[m] = F.softplus(rates).clamp(1e-4, 40.0)
        return out

    def delta_l2(self):
        return (self.dxy.pow(2).mean() + self.dW.pow(2).mean() + self.db.pow(2).mean())


class STTwinV5(nn.Module):
    def __init__(self, n_units: dict[str, int], n_sessions: dict[str, int] | None = None, n_temp: int = N_TEMP):
        super().__init__()
        self.mice = list(n_units.keys())
        self.n_temp = n_temp
        self.core = MultiScaleCore(5)
        self.readouts = nn.ModuleDict()
        n_sessions = n_sessions or {m: 4 for m in self.mice}
        for m, u in n_units.items():
            self.readouts[m] = BaseDeltaReadout(u, n_sessions[m], self.core.out_ch, n_temp)

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x5, mouse: str, session_idx, use_delta=True):
        return self.readouts[mouse](self.core(x5), session_idx, use_delta=use_delta)

    def delta_reg(self):
        return sum(r.delta_l2() for r in self.readouts.values())


def glyph_to_5ch(pix_u8: np.ndarray) -> np.ndarray:
    """(G,64,64) uint8 → (G,5,64,64) float: ink + σ=1,2 directional derivatives."""
    x = (pix_u8.astype(np.float32) / 255.0)
    # sobel-ish via finite differences
    def derivs(img, k):
        # img (G,H,W)
        pad = np.pad(img, ((0, 0), (k, k), (k, k)), mode="edge")
        dx = pad[:, k:-k, 2 * k :] - pad[:, k:-k, : -2 * k]
        dy = pad[:, 2 * k :, k:-k] - pad[:, : -2 * k, k:-k]
        return dx, dy

    dx1, dy1 = derivs(x, 1)
    dx2, dy2 = derivs(x, 2)
    # pack: ink, |∇|_σ1 approx via dx,dy magnitude mean, and signed pair avg
    mag1 = np.sqrt(dx1 * dx1 + dy1 * dy1)
    mag2 = np.sqrt(dx2 * dx2 + dy2 * dy2)
    return np.stack([x, mag1, mag2, 0.5 * (dx1 + dy1), 0.5 * (dx2 + dy2)], 1).astype(np.float32)


def poisson_nll(pred, target):
    """pred/target (B,U,T) Anscombe-ish rates vs counts."""
    return (pred - target * torch.log(pred + 1e-6)).mean()


def corr_loss(pred, target):
    p = pred - pred.mean((0, 2), keepdim=True)
    t = target - target.mean((0, 2), keepdim=True)
    num = (p * t).sum((0, 2))
    den = p.pow(2).sum((0, 2)).sqrt() * t.pow(2).sum((0, 2)).sqrt() + 1e-6
    return (1 - (num / den).mean())
