"""EXP84_v4 Sensorium-style V1 twin: half-pixel stem, Gaussian readout, log-additive rates."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.exp84_forward_v1_twin.v4_data import H_C, N_CH, N_WINDOWS, W_C
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def _gn(c: int) -> nn.GroupNorm:
    g = 8 if c % 8 == 0 else (4 if c % 4 == 0 else 1)
    return nn.GroupNorm(g, c)


class ResBlock(nn.Module):
    def __init__(self, c: int, drop: float = 0.05):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.n1 = _gn(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.n2 = _gn(c)
        self.drop = nn.Dropout2d(drop)

    def forward(self, x):
        y = F.silu(self.n1(self.conv1(x)))
        y = self.drop(self.n2(self.conv2(y)))
        return x + y


class LocalCore(nn.Module):
    """Stem + 3 residual blocks → map at H_c/2 × W_c/2 (~24×24). RF ≈ 15–19 px."""

    def __init__(self, in_ch: int = N_CH, width: int = 48, drop: float = 0.05):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1, bias=False),
            _gn(width),
            nn.SiLU(),
            nn.AvgPool2d(2, stride=2),
        )
        self.blocks = nn.Sequential(ResBlock(width, drop), ResBlock(width, drop), ResBlock(width, drop))
        self.out_ch = width
        self.map_h = H_C // 2
        self.map_w = W_C // 2

    def forward(self, x):
        return self.blocks(self.stem(x))

    def stem_laplacian(self) -> torch.Tensor:
        """Mild L2 Laplacian smoothness on stem conv filters."""
        w = self.stem[0].weight  # (C, in, 3, 3)
        lap = w[:, :, 1:, 1:] + w[:, :, :-1, :-1] + w[:, :, 1:, :-1] + w[:, :, :-1, 1:] - 4 * w[:, :, 1:, 1:]
        # simpler: sum of discrete Laplace on each 3x3
        k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=w.dtype, device=w.device).view(1, 1, 3, 3)
        # apply per-input-channel via groups trick on reshaped
        wr = w.reshape(-1, 1, 3, 3)
        lw = F.conv2d(wr, k, padding=1)
        return (lw**2).mean()


class GaussianReadout(nn.Module):
    """Positive Gaussian spatial pool + bias-free rank-3 spatio-temporal head → delta_log (B,U,W)."""

    def __init__(self, n_units: int, feat_ch: int, n_windows: int = N_WINDOWS, rank: int = 3):
        super().__init__()
        self.n_units = n_units
        self.n_windows = n_windows
        self.rank = rank
        # pre-tanh xy in [-1,1] after tanh; init near 0
        self.xy = nn.Parameter(torch.zeros(n_units, 2))
        # softplus(log_sig)+eps → σ≈0.15 in [-1,1] coords
        # softplus(x)+0.05 = 0.15 → softplus(x)=0.10 → x ≈ log(e^0.1-1) ≈ -2.25
        self.log_sig = nn.Parameter(torch.full((n_units,), -2.25))
        self.channel = nn.Parameter(torch.randn(n_units, feat_ch) * 0.01)
        self.ln = nn.LayerNorm(feat_ch, elementwise_affine=False)
        # bias-free rank-3: (U,C)->(U,R)->(U,W)
        self.proj_a = nn.Parameter(torch.randn(n_units, feat_ch, rank) * 0.01)
        self.proj_b = nn.Parameter(torch.randn(n_units, rank, n_windows) * 0.01)

    def init_sta(self, peaks_yx: np.ndarray):
        """peaks in cropped (0..H_c-1, 0..W_c-1); map via align_corners=False."""
        # After AvgPool2d(2): cell j covers crop pixels [2j, 2j+2); center at 2j+0.5
        # xy_norm = 2*(yx+0.5)/HW - 1 with HW = H_c (crop), matching feature map
        # via: feature index j → crop center 2j+0.5 → same formula with H_map = H_c/2
        # Equivalent: map crop peak → feature coords: y_f = y_c / 2, then
        #   y_norm = 2*(y_f + 0.5) / (H_c/2) - 1 = 2*(y_c + 1)/H_c - 1
        # Spec: xy_norm = 2.0 * (yx + 0.5) / HW - 1.0 with HW = H_c (crop size)
        y = 2.0 * (peaks_yx[:, 0] + 0.5) / H_C - 1.0
        x = 2.0 * (peaks_yx[:, 1] + 0.5) / W_C - 1.0
        y = np.clip(y, -0.98, 0.98)
        x = np.clip(x, -0.98, 0.98)
        # store pre-tanh so tanh(xy) ≈ target
        y = np.arctanh(y)
        x = np.arctanh(x)
        with torch.no_grad():
            self.xy.copy_(torch.from_numpy(np.stack([x, y], 1).astype(np.float32)))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        # align_corners=False grid: linspace equivalent
        ys = torch.linspace(-1 + 1.0 / H, 1 - 1.0 / H, H, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(-1 + 1.0 / W, 1 - 1.0 / W, W, device=feat.device, dtype=feat.dtype)
        # Actually standard align_corners=False: coord j → (2*(j+0.5)/H - 1)
        ys = (2.0 * (torch.arange(H, device=feat.device, dtype=feat.dtype) + 0.5) / H - 1.0)
        xs = (2.0 * (torch.arange(W, device=feat.device, dtype=feat.dtype) + 0.5) / W - 1.0)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        cx = self.xy[:, 0].tanh().clamp(-0.98, 0.98)[:, None, None]
        cy = self.xy[:, 1].tanh().clamp(-0.98, 0.98)[:, None, None]
        sig = (F.softplus(self.log_sig) + 0.05).clamp(0.05, 0.8)[:, None, None]
        g = torch.exp(-0.5 * (((xx - cx) / sig) ** 2 + ((yy - cy) / sig) ** 2))
        g = g / (g.sum((-2, -1), keepdim=True) + 1e-8)
        spat = torch.einsum("bchw,uhw->buc", feat, g)  # B,U,C
        spat = spat * self.channel[None]
        spat = self.ln(spat)
        # rank-3: einsum BUC,UCR -> BUR; BUR,URW -> BUW
        mid = torch.einsum("buc,ucr->bur", spat, self.proj_a)
        delta = torch.einsum("bur,urw->buw", mid, self.proj_b)
        return delta.clamp(-4.0, 4.0)


class JointTwinV4(nn.Module):
    """Shared visual core + per-session Gaussian readouts (Phase0: median cross-sess r < 0.25)."""

    def __init__(
        self,
        n_units: dict[str, int],
        n_sessions: dict[str, int],
        n_windows: int = N_WINDOWS,
        width: int = 48,
    ):
        super().__init__()
        self.mice = list(n_units)
        self.n_sessions = dict(n_sessions)
        self.n_windows = n_windows
        self.core = LocalCore(N_CH, width=width, drop=0.05)
        self.readouts = nn.ModuleDict()
        self.log_mu_base = nn.ParameterDict()
        for m, u in n_units.items():
            ns = n_sessions[m]
            # per-session readouts
            self.readouts[m] = nn.ModuleList(
                [GaussianReadout(u, self.core.out_ch, n_windows) for _ in range(ns)]
            )
            self.log_mu_base[m] = nn.Parameter(torch.full((ns, u, n_windows), -1.0))

    def init_base_rates(self, mouse: str, empiric: np.ndarray):
        """empiric (n_sess, U, W)."""
        with torch.no_grad():
            self.log_mu_base[mouse].copy_(
                torch.from_numpy(np.log(np.maximum(empiric, 1e-3)).astype(np.float32))
            )

    def init_sta_all(self, mouse: str, peaks_by_sess: list[np.ndarray]):
        for si, peaks in enumerate(peaks_by_sess):
            self.readouts[mouse][si].init_sta(peaks)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.core(x)

    def rates_from_feat(
        self, feat: torch.Tensor, mouse: str, session_idx: torch.Tensor
    ) -> torch.Tensor:
        """session_idx: (B,) long. Returns (B, U, W) rates."""
        # group by unique sessions for efficiency
        B = feat.shape[0]
        out = feat.new_zeros(B, self.log_mu_base[mouse].shape[1], self.n_windows)
        for si in session_idx.unique().tolist():
            mask = session_idx == si
            delta = self.readouts[mouse][int(si)](feat[mask])
            log_rate = self.log_mu_base[mouse][int(si)][None] + delta
            out[mask] = torch.exp(log_rate.clamp(-9.0, 4.0))
        return out

    def rates_all_sessions(self, feat: torch.Tensor, mouse: str) -> torch.Tensor:
        """Vectorized: feat (B,C,H,W) → rates (S, B, U, W)."""
        S = self.n_sessions[mouse]
        parts = []
        for si in range(S):
            delta = self.readouts[mouse][si](feat)
            log_rate = self.log_mu_base[mouse][si][None] + delta
            parts.append(torch.exp(log_rate.clamp(-9.0, 4.0)))
        return torch.stack(parts, 0)

    def forward(self, x: torch.Tensor, mouse: str, session_idx: torch.Tensor) -> torch.Tensor:
        return self.rates_from_feat(self.encode(x), mouse, session_idx)

    def freeze_base(self, freeze: bool = True):
        for m in self.mice:
            self.log_mu_base[m].requires_grad_(not freeze)
