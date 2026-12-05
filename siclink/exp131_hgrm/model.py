"""DwiseNeuro V1 Core + True 3-Scale HGRM readout (ZERO BatchNorm, <=450k)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DWSeparableRes(nn.Module):
    def __init__(self, c: int, k: int = 5):
        super().__init__()
        p = k // 2
        self.dw = nn.Conv2d(c, c, k, padding=p, groups=c, bias=False)
        self.pw = nn.Conv2d(c, c, 1, bias=False)
        self.gn = nn.GroupNorm(8, c)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.gn(self.pw(self.dw(x))) + x)


class DwiseNeuroCore(nn.Module):
    """13→48@32 →64@16 →64@8 multi-scale V1 core."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(13, 48, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            DWSeparableRes(48, 5),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(48, 48, 5, stride=2, padding=2, groups=48, bias=False),
            nn.Conv2d(48, 64, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            DWSeparableRes(64, 5),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 64, 3, stride=2, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 64, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            DWSeparableRes(64, 3),
        )

    def forward(self, x: torch.Tensor):
        f32 = self.stem(x)
        f16 = self.stage2(f32)
        f8 = self.stage3(f16)
        return f32, f16, f8


def _gauss_grid(H: int, device, dtype):
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=device, dtype=dtype),
        torch.linspace(-1, 1, H, device=device, dtype=dtype),
        indexing="ij",
    )
    return xx, yy  # (H,H)


class HGRMReadout(nn.Module):
    """3-scale hierarchical Gaussian readout → (B,U,9)."""

    def __init__(self, U: int, rank: int = 4, T: int = 9, drop: float = 0.30):
        super().__init__()
        self.U, self.rank, self.T = U, rank, T
        self.x = nn.Parameter(torch.zeros(U))
        self.y = nn.Parameter(torch.zeros(U))
        # raw → softplus mapped into sigma ranges
        self.raw_s32 = nn.Parameter(torch.zeros(U))
        self.raw_s16 = nn.Parameter(torch.zeros(U))
        self.raw_s8 = nn.Parameter(torch.zeros(U))
        feat_dim = 48 + 64 + 64  # 176
        self.drop = nn.Dropout(drop)
        self.W1 = nn.Parameter(torch.randn(U, feat_dim, rank) * 0.02)
        self.W2 = nn.Parameter(torch.randn(U, rank, T) * 0.02)
        self.b = nn.Parameter(torch.zeros(U, T))

    def set_sta(self, xs: np.ndarray, ys: np.ndarray):
        with torch.no_grad():
            self.x.copy_(torch.tensor(xs, dtype=self.x.dtype))
            self.y.copy_(torch.tensor(ys, dtype=self.y.dtype))
            # mid-range sigmas
            self.raw_s32.fill_(0.0)
            self.raw_s16.fill_(0.0)
            self.raw_s8.fill_(0.0)

    def sigmas(self):
        # map raw → positive ranges via sigmoid
        s32 = 0.05 + 0.20 * torch.sigmoid(self.raw_s32)
        s16 = 0.08 + 0.32 * torch.sigmoid(self.raw_s16)
        s8 = 0.15 + 0.50 * torch.sigmoid(self.raw_s8)
        return s32, s16, s8

    def centers(self):
        return torch.tanh(self.x), torch.tanh(self.y)

    def masks(self, H: int, xu, yu, sig):
        # xu,yu,sig: (U,)
        xx, yy = _gauss_grid(H, xu.device, xu.dtype)
        # (U,H,H)
        dx = xx[None] - xu[:, None, None]
        dy = yy[None] - yu[:, None, None]
        M = torch.exp(-0.5 * (dx * dx + dy * dy) / (sig[:, None, None] ** 2 + 1e-8))
        M = M / (M.sum(dim=(-2, -1), keepdim=True) + 1e-8)
        return M

    def forward(self, f32, f16, f8):
        xu, yu = self.centers()
        s32, s16, s8 = self.sigmas()
        M32 = self.masks(32, xu, yu, s32)
        M16 = self.masks(16, xu, yu, s16)
        M8 = self.masks(8, xu, yu, s8)
        h32 = torch.einsum("bchw,uhw->buc", f32, M32)  # B,U,48
        h16 = torch.einsum("bchw,uhw->buc", f16, M16)
        h8 = torch.einsum("bchw,uhw->buc", f8, M8)
        h = torch.cat([h32, h16, h8], -1)  # B,U,176
        h = self.drop(h)
        z = torch.einsum("buf,ufr->bur", h, self.W1)
        y = torch.einsum("bur,urt->but", z, self.W2) + self.b
        return y

    def scale_energy(self) -> dict:
        with torch.no_grad():
            w = self.W1.detach()  # U,176,r
            e32 = (w[:, :48] ** 2).sum().item()
            e16 = (w[:, 48:112] ** 2).sum().item()
            e8 = (w[:, 112:] ** 2).sum().item()
            tot = e32 + e16 + e8 + 1e-12
            s32, s16, s8 = self.sigmas()
            return dict(
                pct_F32=100 * e32 / tot,
                pct_F16=100 * e16 / tot,
                pct_F8=100 * e8 / tot,
                med_s32=float(s32.median()),
                med_s16=float(s16.median()),
                med_s8=float(s8.median()),
            )


class SessionGains(nn.Module):
    """Per-session affine (da, db) with zero-sum across 3 train sessions."""

    def __init__(self, U: int, n_sess: int = 3):
        super().__init__()
        self.da = nn.Parameter(torch.zeros(n_sess, U))
        self.db = nn.Parameter(torch.zeros(n_sess, U))

    def forward(self, y_shared: torch.Tensor, sess_idx: int | None):
        # y_shared (B,U,T)
        if sess_idx is None:
            return y_shared
        da = self.da - self.da.mean(0, keepdim=True)
        db = self.db - self.db.mean(0, keepdim=True)
        return (1.0 + da[sess_idx][None, :, None]) * y_shared + db[sess_idx][None, :, None]

    def reg(self) -> torch.Tensor:
        da = self.da - self.da.mean(0, keepdim=True)
        db = self.db - self.db.mean(0, keepdim=True)
        return (da ** 2 + db ** 2).mean()


class HGRMTwin(nn.Module):
    def __init__(self, U1: int = 134, U2: int = 78):
        super().__init__()
        self.core = DwiseNeuroCore()
        self.hgrm1 = HGRMReadout(U1)
        self.hgrm2 = HGRMReadout(U2)
        self.gain1 = SessionGains(U1)
        self.gain2 = SessionGains(U2)

    def forward(self, x, sess_idx: int | None = None):
        f32, f16, f8 = self.core(x)
        y1 = self.hgrm1(f32, f16, f8)
        y2 = self.hgrm2(f32, f16, f8)
        return self.gain1(y1, sess_idx), self.gain2(y2, sess_idx)

    def forward_shared(self, x):
        f32, f16, f8 = self.core(x)
        return self.hgrm1(f32, f16, f8), self.hgrm2(f32, f16, f8)

    def n_params(self) -> dict:
        def count(m):
            return sum(p.numel() for p in m.parameters())

        return dict(
            core=count(self.core),
            m1_hgrm=count(self.hgrm1),
            m2_hgrm=count(self.hgrm2),
            session_gains=count(self.gain1) + count(self.gain2),
            total=count(self),
        )

    def has_batchnorm(self) -> bool:
        return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in self.modules())
