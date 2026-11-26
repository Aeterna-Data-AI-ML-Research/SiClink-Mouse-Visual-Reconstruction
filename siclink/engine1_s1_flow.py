#!/usr/bin/env python3
"""Engine 1: conditional 2D rectified-flow U-Net for open-set S1 (mice1 Fold-0).

ALLOW_KAGGLE_SUBMIT=False. Crisp {0,255} decode only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

CROP = (slice(11, 54), slice(15, 53))
N_UNITS_MICE1 = 134
T_BINS = 50


def apply_crop_binary(arr: np.ndarray) -> np.ndarray:
    """Force {0,255} and zero outside active crop."""
    out = np.zeros(arr.shape, dtype=np.uint8)
    ink = (arr >= 128).astype(np.uint8) * 255
    if ink.ndim == 2:
        out[CROP] = ink[CROP]
        return out
    out[:, CROP[0], CROP[1]] = ink[:, CROP[0], CROP[1]]
    return out


def binarize_float(x: np.ndarray, theta: float) -> np.ndarray:
    """x float in ~[0,1] → uint8 {0,255} with crop zeroing."""
    u8 = ((x >= theta).astype(np.uint8) * 255)
    return apply_crop_binary(u8)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t in [0,1]
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 2 * math.pi
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, c: int, t_dim: int, cond_c: int = 0):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c)
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, c * 2)
        self.cond = nn.Conv2d(cond_c, c, 1) if cond_c > 0 else None

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, cond: torch.Tensor | None = None):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.t_proj(t_emb).chunk(2, dim=-1)
        h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        if self.cond is not None and cond is not None:
            if cond.shape[-2:] != h.shape[-2:]:
                cond = F.interpolate(cond, size=h.shape[-2:], mode="bilinear", align_corners=False)
            h = h + self.cond(cond)
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class TemporalEncoder(nn.Module):
    """(B, U, T) → (B, U, 64) per-neuron embeddings + logK conditioning."""

    def __init__(self, n_units: int = N_UNITS_MICE1, t_bins: int = T_BINS, emb: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.unit_bias = nn.Embedding(n_units, emb)
        self.k_mlp = nn.Sequential(nn.Linear(1, emb), nn.GELU(), nn.Linear(emb, emb))
        self.proj = nn.Linear(64 + emb, emb)

    def forward(self, x: torch.Tensor, log_k: torch.Tensor) -> torch.Tensor:
        # x: (B, U, T)
        B, U, T = x.shape
        h = self.stem(x.reshape(B * U, 1, T)).squeeze(-1)  # (B*U, 64)
        h = h.view(B, U, -1)
        ub = self.unit_bias.weight.unsqueeze(0).expand(B, -1, -1)
        k = self.k_mlp(log_k.view(B, 1)).unsqueeze(1).expand(-1, U, -1)
        return self.proj(torch.cat([h + ub, k], dim=-1))  # (B,U,64)


class FlowUNet(nn.Module):
    """Conditional velocity field v_θ(x_t, t | neural)."""

    def __init__(self, n_units: int = N_UNITS_MICE1, width: int = 64, emb: int = 64):
        super().__init__()
        self.temp = TemporalEncoder(n_units=n_units, emb=emb)
        self.t_emb = SinusoidalTimeEmb(emb)
        self.t_mlp = nn.Sequential(nn.Linear(emb, emb * 4), nn.GELU(), nn.Linear(emb * 4, emb * 4))
        t_dim = emb * 4

        self.in_conv = nn.Conv2d(1, width, 3, padding=1)
        self.down1 = ResBlock(width, t_dim, cond_c=emb)
        self.down2 = nn.Conv2d(width, width * 2, 4, stride=2, padding=1)  # 32
        self.mid1 = ResBlock(width * 2, t_dim, cond_c=emb)
        self.down3 = nn.Conv2d(width * 2, width * 4, 4, stride=2, padding=1)  # 16
        self.mid2 = ResBlock(width * 4, t_dim, cond_c=emb)
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 4, stride=2, padding=1)
        self.up_b1 = ResBlock(width * 2, t_dim, cond_c=emb)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 4, stride=2, padding=1)
        self.up_b0 = ResBlock(width, t_dim, cond_c=emb)
        self.out = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 1, 3, padding=1))

        # register STA buffer (filled after fit)
        self.register_buffer("sta", torch.zeros(n_units, 16, 16))

    def set_sta(self, sta: np.ndarray) -> None:
        t = torch.from_numpy(np.asarray(sta, np.float32))
        assert t.shape == self.sta.shape, (t.shape, self.sta.shape)
        self.sta.copy_(t)

    def splat(self, unit_emb: torch.Tensor) -> torch.Tensor:
        # unit_emb (B,U,C), sta (U,16,16) → (B,C,16,16)
        return torch.einsum("buc,uhw->bchw", unit_emb, self.sta)

    def forward(self, x: torch.Tensor, t: torch.Tensor, spikes: torch.Tensor, log_k: torch.Tensor):
        unit_emb = self.temp(spikes, log_k)
        cond = self.splat(unit_emb)  # (B,64,16,16)
        te = self.t_mlp(self.t_emb(t))

        h0 = self.in_conv(x)
        h0 = self.down1(h0, te, cond)
        h1 = self.down2(h0)
        h1 = self.mid1(h1, te, cond)
        h2 = self.down3(h1)
        h2 = self.mid2(h2, te, cond)
        u1 = self.up2(h2) + h1
        u1 = self.up_b1(u1, te, cond)
        u0 = self.up1(u1) + h0
        u0 = self.up_b0(u0, te, cond)
        return self.out(u0)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Data / STA
# ---------------------------------------------------------------------------


@dataclass
class Engine1Data:
    X_tr: np.ndarray  # (2408, 9, 134, 50) float16
    Y_tr: np.ndarray  # (2408, 1, 64, 64) float32 binary
    y_ids: np.ndarray  # (2408,) glyph ids
    X_va: np.ndarray  # (340, R, 134, 50) float16 — ragged padded; use n_rep_va
    n_rep_va: np.ndarray  # (340,)
    Y_va: np.ndarray  # (340, 1, 64, 64)
    va_ids: np.ndarray
    sta: np.ndarray  # (134, 16, 16)
    calib_X: np.ndarray  # (100, R, 134, 50)
    calib_n: np.ndarray
    calib_Y: np.ndarray


def _rank_gauss_2d(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Rank-Gauss over rows for (N, D)."""
    from scipy.stats import norm

    N, D = x.shape
    out = np.empty_like(x, dtype=np.float32)
    for j in range(D):
        col = x[:, j]
        order = np.argsort(col, kind="mergesort")
        ranks = np.empty(N, np.float64)
        ranks[order] = np.arange(1, N + 1, dtype=np.float64)
        # average ties
        # simple: use midranks via scipy alternative — keep argsort stable
        p = (ranks - 0.5) / N
        p = np.clip(p, eps, 1 - eps)
        out[:, j] = norm.ppf(p).astype(np.float32)
    return out


def compute_sta_maps(
    spikes_ut: np.ndarray,
    y_bin: np.ndarray,
    *,
    spat: int = 16,
) -> np.ndarray:
    """spikes (N,U,T), y_bin (N,1,64,64) → STA (U,spat,spat)."""
    N, U, T = spikes_ut.shape
    rate = spikes_ut.mean(-1).astype(np.float64)  # (N,U)
    rate = rate - rate.mean(0, keepdims=True)
    y16 = F.avg_pool2d(torch.from_numpy(y_bin.astype(np.float32)), kernel_size=64 // spat).numpy()
    y16 = y16[:, 0]  # (N,16,16)
    sta = np.zeros((U, spat, spat), np.float32)
    for u in range(U):
        w = rate[:, u]
        denom = np.abs(w).sum() + 1e-8
        sta[u] = ((w[:, None, None] * y16).sum(0) / denom).astype(np.float32)
        s = float(np.abs(sta[u]).max()) + 1e-8
        sta[u] /= s
    return sta


def load_mice1_fold0_engine1(root, pictures: np.ndarray) -> Engine1Data:
    """Build RAM tensors for mice1 Fold-0 only."""
    from siclink.features import count_matrix
    from siclink.validation import build_fold_protocol
    from siclink.whitened_features import rank_gauss_block

    proto = build_fold_protocol(root, fold=0)
    mouse = "mice1"
    train_sess = [s for s in proto["train_sessions"]]
    assert set(train_sess) == {"session1", "session2", "session3"}

    # Per-session RankGauss cubes (S, 134, 50)
    cubes: dict[str, np.ndarray] = {}
    for sess in train_sess + [proto["heldout_session"]]:
        key = f"{mouse}/{sess}"
        block = proto["blocks"][key]
        flat = count_matrix(block, bin_ms=5, binary=False, average_trials=True)
        assert flat.shape[1] == N_UNITS_MICE1 * T_BINS
        rg = rank_gauss_block(flat.astype(np.float32))
        cubes[key] = rg.reshape(len(block), N_UNITS_MICE1, T_BINS).astype(np.float16)

    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    # group by target → up to 9 members (3 sess × 3 fit reps)
    by_g: dict[int, list] = {}
    for it in fit:
        by_g.setdefault(int(it["target"]), []).extend(it["members"])
    assert len(by_g) == 2408, len(by_g)

    y_ids = np.array(sorted(by_g.keys()), np.int64)
    X_tr = np.zeros((2408, 9, N_UNITS_MICE1, T_BINS), np.float16)
    for i, g in enumerate(y_ids):
        mems = by_g[g][:9]
        reps = []
        for m in mems:
            reps.append(cubes[m.block_key][m.sample_index])
        while len(reps) < 9:
            reps.append(reps[len(reps) % max(len(reps), 1)])
        X_tr[i] = np.stack(reps[:9], 0)
    Y_tr = (pictures[y_ids] >= 128).astype(np.float32)[:, None]

    # Val-S1
    va = [it for it in proto["val_s1"] if it["mouse"] == mouse]
    assert len(va) == 340, len(va)
    max_r = max(len(it["members"]) for it in va)
    X_va = np.zeros((340, max_r, N_UNITS_MICE1, T_BINS), np.float16)
    n_rep_va = np.zeros(340, np.int32)
    va_ids = np.zeros(340, np.int64)
    for i, it in enumerate(va):
        va_ids[i] = int(it["target"])
        mems = it["members"]
        n_rep_va[i] = len(mems)
        for j, m in enumerate(mems):
            X_va[i, j] = cubes[m.block_key][m.sample_index]
    Y_va = (pictures[va_ids] >= 128).astype(np.float32)[:, None]

    # STA on train (use mean over 9 reps)
    sta = compute_sta_maps(X_tr.mean(1).astype(np.float32), Y_tr)

    # Calib: 100 train glyphs, use last 3 of 9 reps as "held-out" spikes vs Y
    rng = np.random.default_rng(0)
    calib_idx = rng.choice(2408, size=100, replace=False)
    calib_X = X_tr[calib_idx, 6:9]  # (100,3,134,50)
    calib_n = np.full(100, 3, np.int32)
    calib_Y = Y_tr[calib_idx]

    return Engine1Data(
        X_tr=X_tr,
        Y_tr=Y_tr,
        y_ids=y_ids,
        X_va=X_va,
        n_rep_va=n_rep_va,
        Y_va=Y_va,
        va_ids=va_ids,
        sta=sta,
        calib_X=calib_X,
        calib_n=calib_n,
        calib_Y=calib_Y,
    )


# ---------------------------------------------------------------------------
# Train / Infer
# ---------------------------------------------------------------------------


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if not v.dtype.is_floating_point:
                self.shadow[k] = v.clone()
                continue
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)


@torch.no_grad()
def euler_sample(
    model: nn.Module,
    spikes: torch.Tensor,
    log_k: torch.Tensor,
    *,
    steps: int = 20,
    n_samples: int = 1,
) -> torch.Tensor:
    """Return (n_samples*B, 1, 64, 64) float in roughly [0,1]."""
    B = spikes.shape[0]
    device = spikes.device
    spikes_r = spikes.repeat_interleave(n_samples, dim=0)
    log_k_r = log_k.repeat_interleave(n_samples, dim=0)
    x = torch.randn(B * n_samples, 1, 64, 64, device=device)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((B * n_samples,), i / steps, device=device)
        v = model(x, t, spikes_r, log_k_r)
        x = x + dt * v
    return x.clamp(0, 1)


def pool_spikes(x_reps: np.ndarray, n_rep: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """x_reps (R,U,T) → mean over K sampled reps (U,T)."""
    r = min(n_rep, x_reps.shape[0])
    pick = rng.choice(r, size=min(k, r), replace=(k > r))
    return x_reps[pick].astype(np.float32).mean(0)


def tune_theta(
    model: nn.Module,
    data: Engine1Data,
    device: torch.device,
    *,
    thetas: tuple[float, ...] = (0.45, 0.50, 0.55),
) -> float:
    from siclink.metrics import eval_ocf_uint8

    model.eval()
    rng = np.random.default_rng(1)
    best_t, best_sc = 0.5, -1.0
    for th in thetas:
        preds = []
        gts = []
        for i in range(len(data.calib_Y)):
            sp = pool_spikes(data.calib_X[i], int(data.calib_n[i]), k=3, rng=rng)
            spikes = torch.from_numpy(sp[None]).to(device)
            log_k = torch.tensor([math.log(3.0)], device=device)
            samp = euler_sample(model, spikes, log_k, steps=20, n_samples=1)
            pred = binarize_float(samp[0, 0].cpu().numpy(), th)
            gt = (data.calib_Y[i, 0] * 255).astype(np.uint8)
            preds.append(pred)
            gts.append(apply_crop_binary(gt))
        sc = float(eval_ocf_uint8(np.stack(preds), np.stack(gts), device="cpu").mean())
        if sc > best_sc:
            best_sc, best_t = sc, th
    return best_t


def exact_ocf_medoid(samples_u8: np.ndarray) -> np.ndarray:
    """samples (K,64,64) uint8 → medoid by pairwise Exact-OCF."""
    from siclink.metrics import eval_ocf_uint8

    K = len(samples_u8)
    if K == 1:
        return samples_u8[0]
    # score matrix
    S = np.zeros((K, K), np.float32)
    for i in range(K):
        for j in range(i + 1, K):
            sc = float(eval_ocf_uint8(samples_u8[i][None], samples_u8[j][None], device="cpu")[0])
            S[i, j] = S[j, i] = sc
    mean_sim = S.sum(1) / max(K - 1, 1)
    return samples_u8[int(np.argmax(mean_sim))]
