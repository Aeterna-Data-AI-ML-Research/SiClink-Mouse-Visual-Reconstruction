"""STA-anchored Forward V1 digital twin ``p(neural | glyph)`` (MPS-friendly).

Lightweight depthwise-separable ResNet over 13-channel crisp glyph crops.
All heavy linear algebra (Ledoit-Wolf, SVD) stays on CPU.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


class DWConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False)
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.skip = None
        if stride != 1 or c_in != c_out:
            self.skip = nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False)

    def forward(self, x):
        y = F.gelu(self.bn(self.pw(self.dw(x))))
        if self.skip is not None:
            x = self.skip(x)
        return y + x


class V1ForwardNet(nn.Module):
    """48×44 × 13 → spatial map → per-neuron factorized readout."""

    def __init__(self, n_units: int, n_sessions: int = 5, width: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(13, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
        )
        self.b1 = DWConvBlock(width, width, stride=2)  # 24×22
        self.b2 = DWConvBlock(width, width * 2, stride=2)  # 12×11
        self.drop = nn.Dropout2d(0.15)
        self.spatial = nn.Conv2d(width * 2, n_units, 1, bias=False)  # factorized spatial
        # session FiLM gain/bias over units
        self.sess_gain = nn.Embedding(n_sessions, n_units)
        self.sess_bias = nn.Embedding(n_sessions, n_units)
        nn.init.ones_(self.sess_gain.weight)
        nn.init.zeros_(self.sess_bias.weight)

    def forward(self, x13: torch.Tensor, session_idx: torch.Tensor | None = None) -> torch.Tensor:
        h = self.stem(x13)
        h = self.b1(h)
        h = self.drop(self.b2(h))
        # global spatial sum → (B, U)
        spat = self.spatial(h).mean(dim=(-2, -1))
        if session_idx is None:
            return spat
        g = self.sess_gain(session_idx)
        b = self.sess_bias(session_idx)
        return spat * g + b


def crop_glyph_channels(bin_pics_u8: np.ndarray, energy_12: np.ndarray | None = None) -> np.ndarray:
    """Build 13-ch float32 inputs: crisp crop [8:56,12:56] + 12 contour maps (or zeros)."""
    G = len(bin_pics_u8)
    crisp = (bin_pics_u8 >= 128).astype(np.float32)[:, None, 8:56, 12:56]  # (G,1,48,44)
    if energy_12 is None:
        zeros = np.zeros((G, 12, 48, 44), np.float32)
        return np.concatenate([crisp, zeros], 1)
    e = energy_12[:, :, 8:56, 12:56].astype(np.float32)
    return np.concatenate([crisp, e], 1)


@torch.no_grad()
def contour_maps_12(bin_pics_u8: np.ndarray, device: torch.device) -> np.ndarray:
    from siclink.losses import OrientedContourBank

    x = torch.from_numpy((bin_pics_u8 >= 128).astype(np.float32)[:, None]).to(device)
    bank = OrientedContourBank().to(device)
    mag = bank.magnitudes(x)  # (G,12,64,64)
    return mag.detach().cpu().numpy().astype(np.float32)


def sta_peaks(
    spikes: np.ndarray,
    glyph_ids: np.ndarray,
    glyph_ch: np.ndarray,
    *,
    max_samples: int = 8000,
) -> np.ndarray:
    """Empirical STA peak (y,x) per unit from fold-seen glyphs. spikes (N,U), glyph_ch (G,13,H,W)."""
    N, U = spikes.shape
    rng = np.random.default_rng(0)
    idx = np.arange(N) if N <= max_samples else rng.choice(N, max_samples, replace=False)
    peaks = np.zeros((U, 2), np.float32)
    ink = glyph_ch[glyph_ids[idx], 0]  # (n,H,W)
    for u in range(U):
        w = spikes[idx, u]
        w = w - w.mean()
        if np.allclose(w, 0):
            peaks[u] = [24.0, 22.0]
            continue
        sta = (w[:, None, None] * ink).sum(0)
        flat = int(np.argmax(sta))
        yy, xx = divmod(flat, sta.shape[1])
        peaks[u] = [float(yy), float(xx)]
    return peaks


def ledoit_wolf_precision(residuals: np.ndarray) -> np.ndarray:
    """CPU Ledoit-Wolf precision on within-glyph residuals (N,U)."""
    from sklearn.covariance import LedoitWolf

    X = np.asarray(residuals, dtype=np.float64)
    if len(X) < 8:
        return np.eye(X.shape[1], dtype=np.float64)
    lw = LedoitWolf().fit(X)
    try:
        return np.linalg.inv(lw.covariance_).astype(np.float64)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(lw.covariance_).astype(np.float64)


def noise_precision_ll(
    query: np.ndarray,
    prototypes: np.ndarray,
    precision: np.ndarray,
) -> np.ndarray:
    """Mahalanobis LL: -0.5 (q - μ_c)^T Σ^{-1} (q - μ_c). query (N,U), proto (C,U)."""
    q = query.astype(np.float64)
    mu = prototypes.astype(np.float64)
    P = precision.astype(np.float64)
    # (q - mu) via broadcast — chunk classes
    N, U = q.shape
    C = mu.shape[0]
    out = np.empty((N, C), np.float64)
    chunk = 256
    for c0 in range(0, C, chunk):
        c1 = min(C, c0 + chunk)
        d = q[:, None, :] - mu[None, c0:c1, :]  # (N,Cc,U)
        # d @ P @ d^T
        Pd = d @ P  # (N,Cc,U)
        out[:, c0:c1] = -0.5 * (Pd * d).sum(-1)
    return out.astype(np.float32)


def train_v1_forward_short(
    model: V1ForwardNet,
    X13: torch.Tensor,
    Y: torch.Tensor,
    sess: torch.Tensor,
    *,
    steps: int = 400,
    lr: float = 1e-3,
    device: torch.device,
) -> V1ForwardNet:
    """Short MPS train: MSE on z-scored spike rates."""
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    n = len(X13)
    bs = min(128, n)
    model.train()
    for step in range(steps):
        idx = torch.randint(0, n, (bs,), device=device)
        pred = model(X13[idx], sess[idx])
        tgt = Y[idx]
        loss = F.mse_loss(pred, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model
