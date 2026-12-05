"""STA-initialized center-surround Gaussian-RF readout (~60–100k params)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CenterSurroundGaussianRF(nn.Module):
    """Per-neuron center-surround soft pooling + rank-R spatiotemporal head."""

    def __init__(self, n_units: int, feat_ch: int, n_windows: int = 6, rank: int = 4, map_hw: int = 32):
        super().__init__()
        self.n_units = n_units
        self.feat_ch = feat_ch
        self.n_windows = n_windows
        self.rank = rank
        self.map_hw = map_hw
        self.xy = nn.Parameter(torch.zeros(n_units, 2))
        self.log_sigma_c = nn.Parameter(torch.full((n_units,), math.log(0.12)))
        self.log_delta_s = nn.Parameter(torch.full((n_units,), math.log(0.35 - 0.12)))  # σ_s = σ_c + softplus
        self.w = nn.Parameter(torch.randn(n_units, rank, 2 * feat_ch) * 0.02)
        self.v = nn.Parameter(torch.randn(n_units, rank, n_windows) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_units, n_windows))
        # optional session gain (unused at s4 test → α=1,β=0)
        self.n_sessions_max = 4
        self.session_log_alpha = nn.Parameter(torch.zeros(self.n_sessions_max, n_units))
        self.session_beta = nn.Parameter(torch.zeros(self.n_sessions_max, n_units))

        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, map_hw),
            torch.linspace(-1, 1, map_hw),
            indexing="ij",
        )
        self.register_buffer("grid_y", yy)
        self.register_buffer("grid_x", xx)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def init_sta(self, xy_xy: np.ndarray):
        """xy_xy (U,2) in [-1,1] from STA argmax."""
        with torch.no_grad():
            self.xy.copy_(torch.from_numpy(xy_xy.astype(np.float32)))

    def _gauss_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        # σ_c > 0, σ_s > σ_c
        sig_c = F.softplus(self.log_sigma_c) + 1e-3
        sig_s = sig_c + F.softplus(self.log_delta_s) + 1e-3
        # (U,H,W)
        dy = self.grid_y[None] - self.xy[:, 0, None, None]
        dx = self.grid_x[None] - self.xy[:, 1, None, None]
        r2 = dy * dy + dx * dx
        gc = torch.exp(-0.5 * r2 / (sig_c[:, None, None] ** 2))
        gs = torch.exp(-0.5 * r2 / (sig_s[:, None, None] ** 2))
        gc = gc / gc.sum((-2, -1), keepdim=True).clamp_min(1e-8)
        gs = gs / gs.sum((-2, -1), keepdim=True).clamp_min(1e-8)
        return gc, gs

    def forward(self, F_spatial: torch.Tensor, session_idx: int | None = None) -> torch.Tensor:
        """
        F_spatial: (B, C, H, W)
        returns ŷ: (B, U, T)
        """
        B, C, H, W = F_spatial.shape
        assert C == self.feat_ch and H == self.map_hw
        gc, gs = self._gauss_weights()  # U,H,W
        # pool: (B,U,C) = einsum BCHW,UHW
        fc = torch.einsum("bchw,uhw->buc", F_spatial, gc)
        fs = torch.einsum("bchw,uhw->buc", F_spatial, gs)
        feat = torch.cat([fc, fs], -1)  # B,U,2C
        # low-rank: sum_r (feat · w[u,r]) * v[u,r,t]
        # w: U,R,2C ; v: U,R,T
        proj = torch.einsum("buc,urc->bur", feat, self.w)  # B,U,R
        y = torch.einsum("bur,urt->but", proj, self.v) + self.bias[None]
        if session_idx is not None:
            alpha = torch.exp(self.session_log_alpha[session_idx])  # U
            beta = self.session_beta[session_idx]
            y = alpha[None, :, None] * y + beta[None, :, None]
        return y


def sta_init_xy(Y_train: np.ndarray, ink32: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """
    Y_train: (G,U,T) or (G,U) mean response; ink32 (G,32,32).
    Returns (U,2) in [-1,1].
    """
    if Y_train.ndim == 3:
        resp = Y_train.mean(-1)  # G,U
    else:
        resp = Y_train
    resp = resp[train_idx]
    ink = ink32[train_idx]
    # correlate each unit with ink across glyphs → STA map
    resp_c = resp - resp.mean(0, keepdims=True)
    ink_c = ink - ink.mean(0, keepdims=True)
    # STA[u,h,w] = sum_g resp[g,u] * ink[g,h,w]
    sta = np.einsum("gu,ghw->uhw", resp_c, ink_c)
    U = sta.shape[0]
    xy = np.zeros((U, 2), np.float32)
    coords = np.linspace(-1, 1, 32)
    for u in range(U):
        # blur slightly
        from scipy.ndimage import gaussian_filter

        m = gaussian_filter(sta[u], 1.0)
        iy, ix = np.unravel_index(int(np.argmax(np.abs(m))), m.shape)
        xy[u, 0] = coords[iy]
        xy[u, 1] = coords[ix]
    return xy
