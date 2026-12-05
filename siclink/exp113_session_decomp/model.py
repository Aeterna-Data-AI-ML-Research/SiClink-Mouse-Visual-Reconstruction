"""Session-decomposed readout: μ_shared + zero-sum Δ̃_s with per-session RF residual."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from siclink.exp109_e2e_v1_twin.model import SharedV1Core


def _l2_norm_masks(M: torch.Tensor) -> torch.Tensor:
    """M (..., U, 12, 12) → L2-normalized over spatial dims."""
    n = M.flatten(-2).norm(dim=-1).unsqueeze(-1).unsqueeze(-1) + 1e-6
    return M / n


class SessionDecompReadout(nn.Module):
    """
    Shared day-invariant branch (rank R_shared) + zero-sum per-session residual (rank R_delta).
    forward(F) → μ_shared (B,U,T), delta_centered (S,B,U,T), full (S,B,U,T)
    """

    def __init__(
        self,
        U: int,
        S_tr: int = 3,
        C: int = 80,
        T: int = 9,
        R_shared: int = 6,
        R_delta: int = 2,
        drop: float = 0.25,
    ):
        super().__init__()
        self.U, self.S_tr, self.C, self.T = U, S_tr, C, T
        self.R_shared, self.R_delta = R_shared, R_delta
        self.drop = nn.Dropout(drop)

        # Shared branch (EXP112-identical geometry)
        self.M_shared = nn.Parameter(torch.randn(U, 12, 12) * 0.01)
        self.W_feat_shared = nn.Parameter(torch.randn(U, C, R_shared) * 0.02)
        self.W_time_shared = nn.Parameter(torch.randn(U, R_shared, T) * 0.02)
        self.b_shared = nn.Parameter(torch.zeros(U, T))

        # Per-session residual (zero-sum centered in forward)
        self.M_delta = nn.Parameter(torch.zeros(S_tr, U, 12, 12))
        self.W_feat_delta = nn.Parameter(torch.randn(S_tr, U, C, R_delta) * 1e-3)
        self.W_time_delta = nn.Parameter(torch.randn(S_tr, U, R_delta, T) * 1e-3)
        self.b_delta = nn.Parameter(torch.zeros(S_tr, U, T))

    def M_hat_shared(self) -> torch.Tensor:
        return _l2_norm_masks(self.M_shared)

    def M_delta_centered(self) -> torch.Tensor:
        return self.M_delta - self.M_delta.mean(dim=0, keepdim=True)

    def M_hat_sessions(self) -> torch.Tensor:
        """(S, U, 12, 12) L2-norm(M_shared + M_delta_c)."""
        Mc = self.M_delta_centered()
        return _l2_norm_masks(self.M_shared.unsqueeze(0) + Mc)

    def forward(self, F_core: torch.Tensor):
        """
        F_core (B, C, 12, 12) →
          mu_shared (B, U, T),
          delta_c (S, B, U, T)  zero-sum over S,
          full (S, B, U, T) = mu_shared[None] + delta_c
        """
        Ms = self.M_hat_shared()
        s_sh = self.drop(torch.einsum("bchw,uhw->buc", F_core, Ms))
        h_sh = torch.einsum("buc,ucr->bur", s_sh, self.W_feat_shared)
        mu = self.b_shared + torch.einsum("bur,urt->but", h_sh, self.W_time_shared)

        Mh_s = self.M_hat_sessions()  # S,U,12,12
        s_s = self.drop(torch.einsum("bchw,suhw->sbuc", F_core, Mh_s))
        # per-session residual raw
        h_d = torch.einsum("sbuc,sucr->sbur", s_s, self.W_feat_delta)
        delta_raw = self.b_delta[:, None] + torch.einsum("sbur,surt->sbut", h_d, self.W_time_delta)
        # zero-sum across sessions
        delta_c = delta_raw - delta_raw.mean(dim=0, keepdim=True)
        full = mu.unsqueeze(0) + delta_c
        return mu, delta_c, full

    def predict_shared(self, F_core: torch.Tensor) -> torch.Tensor:
        Ms = self.M_hat_shared()
        s_sh = self.drop(torch.einsum("bchw,uhw->buc", F_core, Ms))
        h_sh = torch.einsum("buc,ucr->bur", s_sh, self.W_feat_shared)
        return self.b_shared + torch.einsum("bur,urt->but", h_sh, self.W_time_shared)

    def reg_M_shared(self) -> torch.Tensor:
        M = self.M_hat_shared()
        tv = (M[:, :, 1:] - M[:, :, :-1]).abs().mean() + (M[:, 1:, :] - M[:, :-1, :]).abs().mean()
        return 1e-3 * M.abs().mean() + 5e-3 * tv

    def reg_M_delta(self) -> torch.Tensor:
        Mc = self.M_delta_centered()
        tv = (Mc[:, :, :, 1:] - Mc[:, :, :, :-1]).abs().mean() + (
            Mc[:, :, 1:, :] - Mc[:, :, :-1, :]
        ).abs().mean()
        return 3e-3 * Mc.abs().mean() + 1e-2 * tv

    def delta_param_list(self):
        return [self.M_delta, self.W_feat_delta, self.W_time_delta, self.b_delta]

    def shared_param_list(self):
        return [self.M_shared, self.W_feat_shared, self.W_time_shared, self.b_shared]


class JointSessionDecompTwin(nn.Module):
    def __init__(self, U1: int = 134, U2: int = 78, S_tr: int = 3, T: int = 9):
        super().__init__()
        self.core = SharedV1Core(13)
        C = self.core.out_ch
        self.readout_m1 = SessionDecompReadout(U1, S_tr=S_tr, C=C, T=T)
        self.readout_m2 = SessionDecompReadout(U2, S_tr=S_tr, C=C, T=T)
        self.S_tr, self.T = S_tr, T

    def forward(self, x):
        f = self.core(x)
        return self.readout_m1(f), self.readout_m2(f)

    def predict_shared(self, x):
        f = self.core(x)
        return self.readout_m1.predict_shared(f), self.readout_m2.predict_shared(f)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_sta(self, sta1: np.ndarray, sta2: np.ndarray) -> None:
        with torch.no_grad():
            self.readout_m1.M_shared.copy_(torch.from_numpy(sta1))
            self.readout_m2.M_shared.copy_(torch.from_numpy(sta2))

    def param_groups(self, lr=2.5e-3, wd_shared=3e-2, wd_delta=0.10):
        core_params = list(self.core.parameters())
        shared = (
            self.readout_m1.shared_param_list()
            + self.readout_m2.shared_param_list()
        )
        delta = (
            self.readout_m1.delta_param_list()
            + self.readout_m2.delta_param_list()
        )
        return [
            {"params": core_params + shared, "lr": lr, "weight_decay": wd_shared},
            {"params": delta, "lr": lr, "weight_decay": wd_delta},
        ]
