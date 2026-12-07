"""1×1 bottleneck + per-mouse 2D Gaussian spatial readout (ZERO BatchNorm, ≤200k)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianSpatialReadout(nn.Module):
    """(B,C,H,W) → (B,U,9) via learned 2D Gaussian RF + low-rank temporal head."""

    def __init__(self, U: int, C_eff: int = 64, rank: int = 6, T: int = 9, drop: float = 0.30):
        super().__init__()
        self.U, self.C_eff, self.rank, self.T = U, C_eff, rank, T
        self.x = nn.Parameter(torch.zeros(U))
        self.y = nn.Parameter(torch.zeros(U))
        self.raw_sigma = nn.Parameter(torch.zeros(U))
        self.drop = nn.Dropout(drop)
        self.W1 = nn.Parameter(torch.randn(U, C_eff, rank) * 0.02)
        self.W2 = nn.Parameter(torch.randn(U, rank, T) * 0.02)
        self.b = nn.Parameter(torch.zeros(U, T))
        # session gains for s0,s1,s2
        self.da = nn.Parameter(torch.zeros(3, U))
        self.db = nn.Parameter(torch.zeros(3, U))

    def set_sta(self, xs: np.ndarray, ys: np.ndarray):
        with torch.no_grad():
            self.x.copy_(torch.as_tensor(xs, dtype=self.x.dtype))
            self.y.copy_(torch.as_tensor(ys, dtype=self.y.dtype))
            self.raw_sigma.zero_()

    def centers(self):
        return torch.tanh(self.x), torch.tanh(self.y)

    def sigma(self):
        # [0.05, 0.45]
        return 0.05 + 0.40 * torch.sigmoid(self.raw_sigma)

    def masks(self, H: int, W: int):
        xu, yu = self.centers()
        sig = self.sigma()
        yy = torch.linspace(-1, 1, H, device=xu.device, dtype=xu.dtype)
        xx = torch.linspace(-1, 1, W, device=xu.device, dtype=xu.dtype)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")  # H,W
        dx = gx[None] - xu[:, None, None]
        dy = gy[None] - yu[:, None, None]
        M = torch.exp(-0.5 * (dx * dx + dy * dy) / (sig[:, None, None] ** 2 + 1e-8))
        M = M / (M.sum(dim=(-2, -1), keepdim=True) + 1e-8)
        return M  # U,H,W

    def forward(self, feat: torch.Tensor, sess_idx: int | None = None):
        # feat: B,C,H,W
        B, C, H, W = feat.shape
        M = self.masks(H, W)  # U,H,W
        h = torch.einsum("bchw,uhw->buc", feat, M)  # B,U,C
        h = self.drop(h)
        y = torch.einsum("buc,ucr->bur", h, self.W1)
        y = torch.einsum("bur,urt->but", y, self.W2) + self.b
        if sess_idx is None:
            return y
        da = self.da[sess_idx]  # U
        db = self.db[sess_idx]
        return (1.0 + da)[None, :, None] * y + db[None, :, None]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class DualMouseReadout(nn.Module):
    def __init__(self, C_all: int, U1: int, U2: int, C_eff: int = 64):
        super().__init__()
        self.C_all, self.C_eff = C_all, C_eff
        if C_all > C_eff:
            self.bottleneck = nn.Sequential(
                nn.Conv2d(C_all, C_eff, 1, bias=False),
                nn.GroupNorm(8, C_eff),
                nn.SiLU(),
            )
        else:
            self.bottleneck = nn.Identity()
            self.C_eff = C_all
        self.m1 = GaussianSpatialReadout(U1, self.C_eff)
        self.m2 = GaussianSpatialReadout(U2, self.C_eff)

    def forward(self, F, sess_idx: int | None = None):
        z = self.bottleneck(F)
        return self.m1(z, sess_idx), self.m2(z, sess_idx)

    def has_batchnorm(self) -> bool:
        return any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) for m in self.modules())

    def param_breakdown(self) -> dict:
        def n(mod):
            return sum(p.numel() for p in mod.parameters())

        bn = n(self.bottleneck) if not isinstance(self.bottleneck, nn.Identity) else 0
        return dict(
            bottleneck=bn,
            m1_readout=n(self.m1),
            m2_readout=n(self.m2),
            session_gains=self.m1.da.numel() + self.m1.db.numel() + self.m2.da.numel() + self.m2.db.numel(),
            total=n(self),
        )
