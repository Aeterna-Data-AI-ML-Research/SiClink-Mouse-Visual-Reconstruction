"""DualLikelihoodReadout: shared mask → 9*U Gaussian + 6*U Softplus Poisson."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.exp109_e2e_v1_twin.model import SharedV1Core


class DualLikelihoodReadout(nn.Module):
    def __init__(self, U: int, C: int = 80, T9: int = 9, T6: int = 6, R_g: int = 6, R_p: int = 4, drop: float = 0.25):
        super().__init__()
        self.U, self.C, self.T9, self.T6 = U, C, T9, T6
        self.drop = nn.Dropout(drop)
        self.M_raw = nn.Parameter(torch.randn(U, 12, 12) * 0.01)
        # Head A — Gaussian 9*U
        self.W_feat_g = nn.Parameter(torch.randn(U, C, R_g) * 0.02)
        self.W_time_g = nn.Parameter(torch.randn(U, R_g, T9) * 0.02)
        self.b_g = nn.Parameter(torch.zeros(U, T9))
        # Head B — Poisson 6*U
        self.W_feat_p = nn.Parameter(torch.randn(U, C, R_p) * 0.02)
        self.W_time_p = nn.Parameter(torch.randn(U, R_p, T6) * 0.02)
        self.b_p = nn.Parameter(torch.zeros(U, T6))

    def M_hat(self) -> torch.Tensor:
        m = self.M_raw
        n = m.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-6
        return m / n

    def forward(self, F_core: torch.Tensor):
        """→ μ_9u (B,U,9), r_6u (B,U,6) Softplus+1e-4."""
        M = self.M_hat()
        s = self.drop(torch.einsum("bchw,uhw->buc", F_core, M))
        h_g = torch.einsum("buc,ucr->bur", s, self.W_feat_g)
        mu = self.b_g + torch.einsum("bur,urt->but", h_g, self.W_time_g)
        h_p = torch.einsum("buc,ucr->bur", s, self.W_feat_p)
        raw = self.b_p + torch.einsum("bur,urt->but", h_p, self.W_time_p)
        r = F.softplus(raw) + 1e-4
        return mu, r

    def reg_M(self) -> torch.Tensor:
        M = self.M_hat()
        tv = (M[:, :, 1:] - M[:, :, :-1]).abs().mean() + (M[:, 1:, :] - M[:, :-1, :]).abs().mean()
        return 1e-3 * M.abs().mean() + 5e-3 * tv

    def init_poisson_bias(self, mean_rate_UT6: np.ndarray) -> None:
        """b_p = inv_softplus(mean_train_rate) so Epoch-0 ≈ empirical rates."""
        x = np.maximum(mean_rate_UT6.astype(np.float64), 1e-4)
        # softplus^{-1}(y) = log(exp(y) - 1)
        inv = np.log(np.expm1(np.minimum(x, 20.0)))
        with torch.no_grad():
            self.b_p.copy_(torch.from_numpy(inv.astype(np.float32)))


class JointDualTwin(nn.Module):
    def __init__(self, U1: int = 134, U2: int = 78):
        super().__init__()
        self.core = SharedV1Core(13)
        C = self.core.out_ch
        self.readout_m1 = DualLikelihoodReadout(U1, C=C)
        self.readout_m2 = DualLikelihoodReadout(U2, C=C)

    def forward(self, x):
        f = self.core(x)
        return self.readout_m1(f), self.readout_m2(f)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_sta(self, sta1: np.ndarray, sta2: np.ndarray) -> None:
        with torch.no_grad():
            self.readout_m1.M_raw.copy_(torch.from_numpy(sta1))
            self.readout_m2.M_raw.copy_(torch.from_numpy(sta2))
