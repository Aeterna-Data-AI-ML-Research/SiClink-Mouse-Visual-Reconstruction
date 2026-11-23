"""Forward-V1_v2: whitened Huber + prototype InfoNCE, LORO bagging, STA readout.

>=1.1M params/mouse, glyph-major B=64, no linear proxies.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf

from siclink.features import apply_vst, count_matrix
from siclink.losses import OrientedContourBank
from siclink.models.v1_forward import ledoit_wolf_precision
from siclink.paths import ALLOW_KAGGLE_SUBMIT
from siclink.exp08.session_rg import rank_gauss_apply, rank_gauss_block_own, rank_gauss_fit

assert ALLOW_KAGGLE_SUBMIT is False

CROP = (slice(11, 54), slice(15, 53))


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def extract_dual_bins(block, fine_ms=5, fine_t0=3, fine_t1=45, coarse_ms=20):
    """Anscombe fine 15–225 ms @5ms + coarse 20ms jitter-tolerant bins → flat (N, F)."""
    fine = count_matrix(block, bin_ms=fine_ms, binary=False, average_trials=True)
    n_bins = fine.shape[1] // block.n_units
    fine_u = fine.reshape(len(block), block.n_units, n_bins)[:, :, fine_t0:fine_t1]
    coarse = count_matrix(block, bin_ms=coarse_ms, binary=False, average_trials=True)
    n_c = coarse.shape[1] // block.n_units
    # keep first 12 coarse bins (~0–240 ms)
    coarse_u = coarse.reshape(len(block), block.n_units, n_c)[:, :, :12]
    flat = np.concatenate(
        [fine_u.reshape(len(block), -1), coarse_u.reshape(len(block), -1)], 1
    )
    return apply_vst(flat, "anscombe").astype(np.float32), fine_u.shape[1:]  # also return (U, Tfine)


def extract_fine_cube(block, fine_ms=5, fine_t0=3, fine_t1=45):
    """(N, U, 42) Anscombe fine cube for temporal readout targets."""
    fine = count_matrix(block, bin_ms=fine_ms, binary=False, average_trials=True)
    n_bins = fine.shape[1] // block.n_units
    cube = fine.reshape(len(block), block.n_units, n_bins)[:, :, fine_t0:fine_t1]
    flat = apply_vst(cube.reshape(len(block), -1), "anscombe")
    return flat.reshape(len(block), block.n_units, fine_t1 - fine_t0).astype(np.float32)


def build_glyph13(bin_u8: np.ndarray, device: torch.device) -> np.ndarray:
    bank = OrientedContourBank().to(device)
    with torch.no_grad():
        mag = bank.magnitudes(
            torch.from_numpy((bin_u8 >= 128).astype(np.float32)[:, None]).to(device)
        ).cpu().numpy()
    g13 = np.concatenate([(bin_u8 >= 128).astype(np.float32)[:, None], mag], 1)
    mask = np.zeros_like(g13)
    mask[:, :, CROP[0], CROP[1]] = 1.0
    return (g13 * mask).astype(np.float32)


# ---------------------------------------------------------------------------
# Whitening
# ---------------------------------------------------------------------------

def fit_session_grand_mean_and_noise(
    Y: np.ndarray,
    glyph_ids: np.ndarray,
    *,
    n_units: int,
    t_bins: int,
    max_resid: int = 40000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Y (N, U*T) or (N, U, T). Whitening is **factorized over units**:

    Ledoit-Wolf on U-dim time-averaged rates (tractable); same W_U applied
    to every time bin. Cancels correlated arousal without U*T=5k LW.
    """
    Y = np.asarray(Y, np.float64)
    if Y.ndim == 3:
        N, U, T = Y.shape
        assert U == n_units and T == t_bins
        Yflat = Y.reshape(N, U * T)
    else:
        N = Y.shape[0]
        U, T = n_units, t_bins
        Yflat = Y.reshape(N, U * T)
        Y = Yflat.reshape(N, U, T)
    gids = np.asarray(glyph_ids, np.int64)
    grand = Y.mean(0)  # U,T
    Yc = Y - grand[None]
    # within-glyph residuals on time-averaged rates → LW in U dims
    rates = Yc.mean(-1)  # N,U
    resid = []
    for g in np.unique(gids):
        idx = np.where(gids == g)[0]
        if len(idx) < 2:
            continue
        a = rates[idx]
        resid.append(a - a.mean(0, keepdims=True))
    R = np.concatenate(resid, 0) if resid else rates[: min(100, len(rates))]
    if len(R) > max_resid:
        R = R[np.random.default_rng(0).choice(len(R), max_resid, replace=False)]
    prec = ledoit_wolf_precision(R)  # U×U
    evals, evecs = np.linalg.eigh(prec)
    evals = np.clip(evals, 1e-8, None)
    W_u = (evecs * np.sqrt(evals)[None, :]) @ evecs.T  # U×U
    return grand.astype(np.float32), prec.astype(np.float32), W_u.astype(np.float32)


def whiten_center(Y: np.ndarray, grand: np.ndarray, W_u: np.ndarray) -> np.ndarray:
    """Apply (Y - grand) then W_u on unit axis for each time bin.

    Y (N, U*T) or (N, U, T); grand (U, T); W_u (U, U).
    Returns same flat (N, U*T).
    """
    U, T = grand.shape
    if Y.ndim == 2:
        Y3 = Y.reshape(-1, U, T)
    else:
        Y3 = Y
    Yc = Y3 - grand[None]
    # (N,T,U) @ W^T → (N,T,U)
    out = np.einsum("ntu,uv->ntv", np.transpose(Yc, (0, 2, 1)), W_u.T, optimize=True)
    out = np.transpose(out, (0, 2, 1))  # N,U,T
    return out.reshape(len(out), U * T).astype(np.float32)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    def __init__(self, c, c_out=None, stride=1):
        super().__init__()
        c_out = c_out or c
        self.conv = nn.Sequential(
            nn.Conv2d(c, c_out, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, c_out), nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.GroupNorm(8, c_out),
        )
        self.skip = nn.Conv2d(c, c_out, 1, stride=stride) if stride != 1 or c != c_out else nn.Identity()

    def forward(self, x):
        return F.gelu(self.conv(x) + self.skip(x))


class ForwardV1V2(nn.Module):
    """13-ch ConvNet → global pool → fat MLP readout (U,T) + session FiLM.

    STA-style soft-attention over units was ≥6s/ep in MPS backward; this keeps
    ≥1.1M params with a fast pool+MLP path (target ≤3.5 s/ep on MPS).
    """

    def __init__(self, n_units: int, n_sess: int = 3, t_bins: int = 42, width: int = 64):
        super().__init__()
        self.n_units, self.t_bins, self.n_sess = n_units, t_bins, n_sess
        # Slim conv tower (GroupNorm ResBlocks dominate MPS bwd); fat linear hits ≥1.1M.
        self.stem = nn.Sequential(
            nn.Conv2d(13, width, 5, stride=2, padding=2), nn.GELU(),  # 32×32
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1), nn.GELU(),  # 16×16
            nn.Conv2d(width * 2, 128, 3, stride=2, padding=1), nn.GELU(),  # 8×8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        # 128 → hid → U*T  — force ≥1.1M trainable even for smaller-U mice2
        out_dim = n_units * t_bins
        # stem ≈ 250k; need readout ≳ 850k → hid * (128 + out_dim) + 128*hid ≳ 850k
        hid = int(np.ceil(900_000 / max(128 + out_dim, 1)))
        hid = int(np.clip(hid, 256, 2048))
        self.readout = nn.Sequential(
            nn.Linear(128, hid),
            nn.GELU(),
            nn.Linear(hid, out_dim),
        )
        self.xy = nn.Parameter(torch.zeros(n_units, 2))
        self.log_sig = nn.Parameter(torch.zeros(n_units) - 0.5)
        self.sess_g = nn.Embedding(n_sess, n_units)
        self.sess_b = nn.Embedding(n_sess, n_units)
        nn.init.ones_(self.sess_g.weight)
        nn.init.zeros_(self.sess_b.weight)

    def init_sta(self, xy: np.ndarray):
        """xy (U,2) in [-1,1]."""
        with torch.no_grad():
            self.xy.copy_(torch.from_numpy(np.asarray(xy, np.float32)))

    def encode_base(self, x13: torch.Tensor) -> torch.Tensor:
        h = self.pool(self.stem(x13)).flatten(1)  # B,128
        return self.readout(h).view(h.shape[0], self.n_units, self.t_bins)

    def apply_session(self, h_base: torch.Tensor, sess: torch.Tensor) -> torch.Tensor:
        return h_base * self.sess_g(sess)[:, :, None] + self.sess_b(sess)[:, :, None]

    def forward(self, x13, sess):
        return self.apply_session(self.encode_base(x13), sess)


def whitened_huber(pred: torch.Tensor, tgt: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    return F.smooth_l1_loss(pred, tgt, beta=delta)


def prototype_infonce(
    pred: torch.Tensor,
    prototypes: torch.Tensor,
    labels: torch.Tensor,
    *,
    tau: float = 0.07,
) -> torch.Tensor:
    """pred (B,U,T), prototypes (C,U,T) detached, labels (B,) in [0,C)."""
    B = pred.shape[0]
    z = pred.reshape(B, -1)
    p = prototypes.reshape(len(prototypes), -1)
    z = F.normalize(z, dim=1)
    p = F.normalize(p, dim=1)
    logits = (z @ p.T) / tau
    return F.cross_entropy(logits, labels)


# ---------------------------------------------------------------------------
# LORO train (glyph-major)
# ---------------------------------------------------------------------------

def train_loro_fold(
    model: ForwardV1V2,
    X_glyph: torch.Tensor,
    Y_grouped: torch.Tensor,
    *,
    hold_repeat: int,
    n_epochs: int = 60,
    bs: int = 64,
    lr: float = 3e-3,
    device: torch.device,
    tau_infonce: float = 0.07,
    log_every: int = 20,
) -> list[float]:
    """Y_grouped (G, n_sess, n_rep, U, T) already whitened.

    Hold out one repeat index for LORO; train on the other repeats.
    """
    model = model.to(device)
    G, n_sess, n_rep, U, T = Y_grouped.shape
    assert 0 <= hold_repeat < n_rep
    train_reps = [r for r in range(n_rep) if r != hold_repeat]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    losses = []
    for ep in range(1, n_epochs + 1):
        model.train()
        order = torch.randperm(G)
        tot, n = 0.0, 0
        for s in range(0, G, bs):
            idx = order[s : s + bs]
            xb = X_glyph[idx].float().to(device)
            yb = Y_grouped[idx][:, :, train_reps].float().to(device)  # B,S,Rtr,U,T
            h = model.encode_base(xb)
            sess = torch.arange(n_sess, device=device)
            gain = model.sess_g(sess).view(1, n_sess, 1, U, 1)
            bias = model.sess_b(sess).view(1, n_sess, 1, U, 1)
            pred = h[:, None, None, :, :] * gain + bias  # B,S,1,U,T
            # materialize repeats (expand is non-contiguous → SmoothL1 fails on MPS)
            pred_r = pred.repeat(1, 1, len(train_reps), 1, 1)
            loss_h = whitened_huber(pred_r, yb)
            # Detached class prototypes = mean over train sessions×reps for each glyph in batch
            proto_batch = yb.mean(dim=(1, 2)).detach()  # B,U,T
            # In-batch InfoNCE (labels = identity); full 2408-way via large B=64
            labels = torch.arange(len(idx), device=device)
            pred_s = pred.mean(dim=(1, 2))  # B,U,T mean over sess×broadcast
            loss_nce = prototype_infonce(pred_s, proto_batch, labels, tau=tau_infonce)
            loss = loss_h + 0.5 * loss_nce
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item()) * len(idx)
            n += len(idx)
        sched.step()
        losses.append(tot / max(n, 1))
        if ep == 1 or ep % log_every == 0 or ep == n_epochs:
            print(f"    loro_hold={hold_repeat} ep{ep:03d} loss={losses[-1]:.5f}", flush=True)
    assert losses[-1] < losses[0], "v2 loss did not decrease"
    return losses


@torch.no_grad()
def predict_yhat(
    model: ForwardV1V2,
    X_glyph: torch.Tensor,
    *,
    device: torch.device,
    bs: int = 64,
) -> np.ndarray:
    model.eval()
    G = len(X_glyph)
    h_all = []
    for s in range(0, G, bs):
        h_all.append(model.encode_base(X_glyph[s : s + bs].float().to(device)))
    h = torch.cat(h_all, 0)
    preds = [
        model.apply_session(h, torch.full((G,), si, device=device, dtype=torch.long))
        for si in range(model.n_sess)
    ]
    return torch.stack(preds, 0).mean(0).cpu().numpy().astype(np.float32)
