"""Shared V1 CNN core + free L2-normalized spatial-mask readout (zero BatchNorm)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):
    def __init__(self, ch: int, k: int = 3, dilation: int = 1, groups: int = 8):
        super().__init__()
        pad = dilation * (k // 2)
        self.conv = nn.Conv2d(ch, ch, k, padding=pad, dilation=dilation, bias=False)
        self.gn = nn.GroupNorm(groups, ch)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.gn(self.conv(x)))


class SharedV1Core(nn.Module):
    def __init__(self, in_ch: int = 13):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.down1 = nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False)
        self.stage1 = nn.Sequential(ResConvBlock(48), ResConvBlock(48))
        self.down2 = nn.Conv2d(48, 64, 3, stride=2, padding=1, bias=False)
        self.stage2 = nn.Sequential(ResConvBlock(64, dilation=1), ResConvBlock(64, dilation=2))
        self.fuse = nn.Sequential(
            nn.Conv2d(48 + 64, 80, 1, bias=False),
            nn.GroupNorm(8, 80),
            nn.SiLU(),
        )
        self.out_ch = 80

    def forward(self, x):
        x = self.stem(x)
        s1 = self.stage1(self.down1(x))
        s2 = self.stage2(self.down2(s1))
        s1p = F.avg_pool2d(s1, 2)
        return self.fuse(torch.cat([s1p, s2], 1))


class FreeNormSpatialMaskReadout(nn.Module):
    def __init__(self, U: int, C: int = 80, T: int = 6, R: int = 4, drop: float = 0.25):
        super().__init__()
        self.U, self.C, self.T, self.R = U, C, T, R
        self.M_raw = nn.Parameter(torch.randn(U, 12, 12) * 0.01)
        self.drop = nn.Dropout(drop)
        self.W_feat = nn.Parameter(torch.randn(U, C, R) * 0.02)
        self.W_time = nn.Parameter(torch.randn(U, R, T) * 0.02)
        self.b = nn.Parameter(torch.zeros(U, T))

    def M_hat(self) -> torch.Tensor:
        m = self.M_raw
        n = m.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-6
        return m / n

    def forward(self, F_core: torch.Tensor) -> torch.Tensor:
        M = self.M_hat()
        s = self.drop(torch.einsum("bchw,uhw->buc", F_core, M))
        h = torch.einsum("buc,ucr->bur", s, self.W_feat)
        return self.b + torch.einsum("bur,urt->but", h, self.W_time)

    def reg_M(self) -> torch.Tensor:
        M = self.M_hat()
        tv = (M[:, :, 1:] - M[:, :, :-1]).abs().mean() + (M[:, 1:, :] - M[:, :-1, :]).abs().mean()
        return 1e-3 * M.abs().mean() + 5e-3 * tv

    def median_rf_l1_ratio(self) -> float:
        with torch.no_grad():
            M = self.M_hat().detach().cpu().numpy()
            l1 = np.abs(M).reshape(self.U, -1).sum(1)
            return float(np.median(l1 / (144**0.5)))


class JointMultiMouseTwin(nn.Module):
    def __init__(self, U1: int = 134, U2: int = 78, T: int = 6):
        super().__init__()
        self.core = SharedV1Core(13)
        C = self.core.out_ch
        self.readout_m1 = FreeNormSpatialMaskReadout(U1, C=C, T=T)
        self.readout_m2 = FreeNormSpatialMaskReadout(U2, C=C, T=T)

    def forward(self, x):
        f = self.core(x)
        return self.readout_m1(f), self.readout_m2(f)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_sta(self, sta1: np.ndarray, sta2: np.ndarray) -> None:
        with torch.no_grad():
            self.readout_m1.M_raw.copy_(torch.from_numpy(sta1))
            self.readout_m2.M_raw.copy_(torch.from_numpy(sta2))
