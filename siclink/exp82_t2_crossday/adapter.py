"""Low-rank per-unit/per-window gain–offset session adapter (identity at init)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.exp66_visual_retrieval import neural_features

WINDOWS = ((3, 7), (7, 11), (11, 16), (16, 23))
N_WINDOWS = len(WINDOWS)


def feature_dim(n_units: int) -> int:
    return n_units * N_WINDOWS


def unlabeled_swap_summaries(raw_day: np.ndarray, variant: str = "A") -> tuple[np.ndarray, np.ndarray]:
    """Build unlabeled session summaries from 2-repeat halves (no glyph labels).

    raw_day: (G, 4, U, T)
    Returns (summary_fit, summary_score) each (D,) — swap halves for the other call.
    Variant B concatenates the full-block mean summary.
    """
    assert raw_day.ndim == 4 and raw_day.shape[1] == 4
    feats = neural_features(raw_day)  # (G, 4, D)
    half_a = feats[:, [0, 1]].mean(1).mean(0)  # (D,)
    half_b = feats[:, [2, 3]].mean(1).mean(0)
    if variant == "B":
        block = feats.mean((0, 1))
        half_a = np.concatenate([half_a, block])
        half_b = np.concatenate([half_b, block])
    return half_a.astype(np.float32), half_b.astype(np.float32)


def apply_gain_offset_features(feats: np.ndarray, gain: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """feats (..., D); gain/offset (D,). Identity when gain=1, offset=0."""
    return (feats * gain + offset).astype(np.float32)


class LowRankSessionAdapter(nn.Module):
    """Maps unlabeled session summary → (Δg, Δb); gain=1+Δg, offset=Δb."""

    def __init__(self, n_units: int, rank: int = 4, hidden: int = 64, variant: str = "A"):
        super().__init__()
        self.n_units = n_units
        self.rank = rank
        self.variant = variant
        d = feature_dim(n_units)
        in_dim = d * 2 if variant == "B" else d
        self.summary_dim = in_dim
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * rank),
        )
        # Factors start at 0 → Δg=Δb=0 (identity) for any session code.
        # Keep encoder last layer trainable/nonzero so gradients reach Ug/Ub.
        self.Ug = nn.Parameter(torch.zeros(d, rank))
        self.Ub = nn.Parameter(torch.zeros(d, rank))
        nn.init.normal_(self.enc[-1].weight, std=0.02)
        nn.init.zeros_(self.enc[-1].bias)

    def deltas(self, summary: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """summary (B, S) or (S,) → Δg, Δb (B, D) or (D,)."""
        squeeze = summary.ndim == 1
        if squeeze:
            summary = summary[None]
        z = self.enc(summary)  # (B, 2R)
        zg, zb = z[:, : self.rank], z[:, self.rank :]
        dg = zg @ self.Ug.T
        db = zb @ self.Ub.T
        if squeeze:
            return dg[0], db[0]
        return dg, db

    def gain_offset(self, summary: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dg, db = self.deltas(summary)
        return 1.0 + dg, db

    def forward_features(self, feats: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        gain, offset = self.gain_offset(summary)
        while gain.ndim < feats.ndim:
            gain = gain.unsqueeze(0)
            offset = offset.unsqueeze(0)
        return feats * gain + offset

    def identity_params_ok(self, atol: float = 1e-7) -> bool:
        with torch.no_grad():
            device = self.Ug.device
            s = torch.zeros(self.summary_dim, device=device)
            g, b = self.gain_offset(s)
            return bool(torch.allclose(g, torch.ones_like(g), atol=atol) and torch.allclose(b, torch.zeros_like(b), atol=atol))


class GlobalGainAdapter(nn.Module):
    """Scalar gain control (identity at g=1)."""

    def __init__(self):
        super().__init__()
        self.log_g = nn.Parameter(torch.zeros(()))

    def gain(self) -> torch.Tensor:
        return torch.exp(self.log_g)

    def forward_features(self, feats: torch.Tensor, summary: torch.Tensor | None = None) -> torch.Tensor:
        return feats * self.gain()
