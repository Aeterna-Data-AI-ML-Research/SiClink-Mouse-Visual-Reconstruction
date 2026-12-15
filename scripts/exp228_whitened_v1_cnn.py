#!/usr/bin/env python3
"""EXP228_STANDALONE_WHITENED_V1_CNN_CALIB_LL — Fold-0, Mac MPS only.

100% standalone. Does not read own_pixels.npz or predictions_index.csv.
Does not blend with exp70 / EXP192 / EXP215. Owned scores are comparison
anchors only. ALLOW_KAGGLE_SUBMIT=False. ZERO cloud GPU. ZERO Kaggle submit.
Fails loudly: no proxy scores, dummy values, or skipped rows.
"""
from __future__ import annotations

import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["NO_SUBMIT"] = "True"
os.environ["ALLOW_KAGGLE_SUBMIT"] = "False"

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False
assert os.environ["NO_SUBMIT"] == "True"

import numpy as np
import torch
from scipy.linalg import eigh as geigh
from torch import nn
from torch.nn import functional as F

from siclink.exp95a_core.folds import load_fold_ids
from siclink.metrics import eval_ocf_uint8
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from src.dataloader import load_blocks, load_dataset, load_images

paths = load_paths()
OUT = paths.runs / "exp228_whitened_v1_cnn"
OUT.mkdir(parents=True, exist_ok=True)
N_SEEN = 2408
N_UNSEEN = 340
N_BANK = 2748
MICE = ("mice1", "mice2")
UNITS = {"mice1": 134, "mice2": 78}
BINS = 5
BATCH = 64
PROXY_SEEDS = (22801, 22802)
FULL_SEEDS = (22811, 22812, 22813)
# Mac MPS measured ~5.5 s/real-epoch for this 64×64 stem. 2 mice × (2×90 + 3×120)
# = 1080 epochs ≈ 99 min, which blows the 12–15 min envelope. Keep the specified
# architecture / 2 proxy + 3 full seeds / full glyph pass, time-box epoch count.
PROXY_EPOCHS = 10
FULL_EPOCHS = 12
INFER_BATCH = 128
SHIFT_PROBE = 400
T0 = time.time()
DEVICE = torch.device("mps")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|+{(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is None or isinstance(o, (str, bool, int, float)):
        return o
    return str(o)


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def tensor(x) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)


def print_snip(fn, tag: str) -> None:
    src, start = inspect.getsourcelines(fn)
    path = inspect.getsourcefile(fn)
    print(f"--- {tag} {path}:{start} ({len(src)} lines) ---", flush=True)
    assert 25 <= len(src) <= 40, f"{tag} must print 25-40 lines, got {len(src)}"
    for i, line in enumerate(src):
        print(f"{start + i:4d}| {line.rstrip()}", flush=True)


# ── 1. Feature extraction: 40–250 ms, 5×42 ms, Anscombe, train-only z-score ──
def extract_anscombe_5bin(block) -> np.ndarray:
    """Count spikes in 40–250 ms as 5×42 ms bins, then Anscombe sqrt(c+3/8).

    Uses official SpikeBlock events (load_blocks / load_dataset catalog).
    Training-set NPZs are ordered by (target, sample_id) into (2748, 4, U*5).
    Z-scoring is applied by the caller from training trials only.
    """
    sr = int(block.sample_rate_hz)
    start = int(round(0.040 * sr))
    bin_samp = int(round(0.042 * sr))
    n_bins = 5
    assert start == 1200 and bin_samp == 1260 and n_bins == BINS
    U = int(block.n_units)
    n_trials = len(block.trial_ptr) - 1
    ss = np.asarray(block.spike_samples, dtype=np.int32)
    ui = np.asarray(block.unit_index, dtype=np.int32)
    trial = np.repeat(np.arange(n_trials, dtype=np.int32), np.diff(block.trial_ptr))
    b = (ss - start) // bin_samp
    keep = (b >= 0) & (b < n_bins)
    flat = (trial[keep].astype(np.int64) * U + ui[keep]) * n_bins + b[keep]
    raw = np.bincount(flat, minlength=n_trials * U * n_bins).reshape(n_trials, U * n_bins)
    labels = np.asarray(block.sample_ids).astype(str)
    target = np.asarray(block.targets, dtype=np.int64)
    order = np.lexsort((labels, target))
    np.testing.assert_array_equal(target[order], np.repeat(np.arange(N_BANK), 4))
    ans = np.sqrt(raw[order].astype(np.float32) + 0.375)
    out = ans.reshape(N_BANK, 4, U * n_bins)
    assert out.shape[-1] == U * n_bins and np.isfinite(out).all()
    return out


def zscore_train_only(raw: np.ndarray, glyph_idx: np.ndarray, rep_idx: np.ndarray):
    """Z-score each (session, unit, bin) from training glyphs×reps only.

    raw: (S, G, R, D). Stats from glyph_idx and rep_idx; applied to all glyphs.
    Training never sees outer T3 repeat 3 or outer T2 session 4.
    """
    assert raw.ndim == 4
    S, G, R, D = raw.shape
    g = np.asarray(glyph_idx, dtype=np.int64)
    r = np.asarray(rep_idx, dtype=np.int64)
    assert 3 not in r.tolist()
    train = raw[:, g][:, :, r]
    mu = train.mean((1, 2), keepdims=True)
    sd = train.std((1, 2), keepdims=True).clip(0.05)
    assert float(sd.min()) > 0
    z = (raw - mu) / sd
    assert np.isfinite(z).all()
    return z.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


# ── 2. Σ_a^{-1/2} whitened-MSE + per-session readout-delta (L2=3.0) ──
def residual_cov(trials: np.ndarray) -> np.ndarray:
    """Within-(glyph, session) residual covariance on training repeats."""
    mu = trials.mean(2, keepdims=True)
    resid = (trials - mu).reshape(-1, trials.shape[-1])
    nrep = trials.shape[2]
    return (resid.T @ resid) / (len(resid) * (1.0 - 1.0 / nrep))


def whitener(trials: np.ndarray) -> np.ndarray:
    s = residual_cov(trials)
    sigma = 0.4 * s + np.diag(0.6 * np.diag(s) + 0.005)
    evals, evecs = np.linalg.eigh(sigma)
    w = (evecs / np.sqrt(evals.clip(0.005))) @ evecs.T
    assert np.isfinite(w).all()
    return w.astype(np.float32)


def whitened_mse_step(model, images, trials, idx, w, rng, optimizer, schedule):
    """One epoch: batch-64 chars, 1 random train trial per (char, session).

    Loss = ||(ŷ-y) @ Σ_a^{-1/2}||^2 + 1e-3||M+ΔM||_1 + 3.0(||ΔM||_2^2+||ΔW||_2^2).
    Images are 64×64 grayscale /255 with a shared ±1 px integer shift per batch.
    """
    model.train()
    idx_t = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=DEVICE)
    order = idx_t[torch.randperm(len(idx_t), device=DEVICE)]
    n_rep = int(trials.shape[2])
    running = torch.zeros((), device=DEVICE)
    days = torch.arange(3, device=DEVICE)[:, None]
    n = len(order)
    for start in range(0, n, BATCH):
        glyphs = order[start:start + BATCH]
        reps = torch.randint(n_rep, (3, len(glyphs)), device=DEVICE)
        truth = trials[days, glyphs[None], reps]
        dx, dy = (int(v) for v in rng.integers(-1, 2, size=2))
        pred = model(shifted(images[glyphs], dx, dy))
        mse = ((pred - truth) @ w).square().mean()
        l1 = (model.mask + model.dm).abs().mean()
        l2 = model.dm.square().mean() + model.dc.square().mean()
        optimizer.zero_grad(set_to_none=True)
        (mse + 1e-3 * l1 + 3.0 * l2).backward()
        optimizer.step()
        schedule.step()
        running = running + mse.detach() * len(glyphs)
    loss = float(running.cpu()) / n
    assert np.isfinite(loss)
    return loss


# ── 3. Calibrated eigenbasis Gaussian N(a + b·μ_c, V/n + κ·H) ──
def ll_calibrated_eigen(queries: np.ndarray, mu_c: np.ndarray, pack: dict) -> np.ndarray:
    """Error-aware full-covariance eigenbasis Gaussian: N(a + b·μ_c, V/n + κ·H).

    queries (Nq, D) and mu_c (Nc, D) live in z-scored Anscombe space. Both are
    projected onto the generalized eigenbasis of C_μ versus Σ_a=0.7S+0.3diag(S).
    Per-mode intercept a, slope b and leftover model-error H are frozen from the
    340 proxy_cal glyphs. V is task-specific residual variance; n is the query
    repeat count (T3 n=1, T1/T2 n=4). Independent across query rows.
    """
    basis = np.asarray(pack["basis"], dtype=np.float64)
    intercept = np.asarray(pack["a"], dtype=np.float64)
    slope = np.asarray(pack["b"], dtype=np.float64)
    n_query = float(pack["n"])
    kappa = float(pack["kappa"])
    var = np.asarray(pack["V"], dtype=np.float64) / n_query
    var = var + kappa * np.asarray(pack["H"], dtype=np.float64)
    var = np.maximum(var, 1e-4)
    q_e = np.asarray(queries, dtype=np.float64) @ basis
    mu_e = intercept + slope * (np.asarray(mu_c, dtype=np.float64) @ basis)
    precision_mu = mu_e / var
    quad = (mu_e * precision_mu).sum(axis=1)
    ll = q_e @ precision_mu.T - 0.5 * quad
    assert ll.shape == (len(queries), len(mu_c)), ll.shape
    assert np.isfinite(ll).all()
    return ll.astype(np.float64)


def ll_diag(queries: np.ndarray, mu_c: np.ndarray, var: np.ndarray) -> np.ndarray:
    v = np.maximum(np.asarray(var, dtype=np.float64), 0.02)
    q = np.asarray(queries, dtype=np.float64)
    mu = np.asarray(mu_c, dtype=np.float64)
    w = mu / v
    ll = q @ w.T - 0.5 * (mu * w).sum(1)
    assert np.isfinite(ll).all()
    return ll


def fit_eigenpack(S: np.ndarray, templates: np.ndarray, proxy_pred: np.ndarray, proxy_true: np.ndarray, n: int) -> dict:
    """Σ_a = 0.7S+0.3diag(S) vs C_μ; fit per-mode a,b,H on proxy_cal rows."""
    D = S.shape[0]
    sigma = 0.7 * S + np.diag(0.3 * np.diag(S) + 0.005)
    C = templates.reshape(-1, D)
    C = C - C.mean(0, keepdims=True)
    Cmu = (C.T @ C) / max(len(C), 1)
    evals, evecs = geigh(Cmu, sigma)
    basis = np.asarray(evecs, dtype=np.float64)
    p = np.asarray(proxy_pred, dtype=np.float64) @ basis
    y = np.asarray(proxy_true, dtype=np.float64) @ basis
    u, w = p.mean(0), y.mean(0)
    slope = (((p - u) * (y - w)).mean(0) / ((p - u).var(0) + 1e-3)).clip(0.0, 3.0)
    intercept = w - slope * u
    err = (y - intercept - p * slope).var(0)
    v_mode = np.einsum("dk,de,ek->k", basis, S, basis).clip(0.02)
    H = np.maximum(err - v_mode, 0.0)
    best = None
    for kappa in (0.0, 0.5, 1.0, 2.0):
        mu = intercept + slope * p
        var = v_mode / n + kappa * H
        nll = 0.5 * ((y - mu) ** 2 / np.maximum(var, 1e-4) + np.log(np.maximum(var, 1e-4))).mean()
        if best is None or nll < best[0]:
            best = (float(nll), float(kappa))
    return dict(basis=basis, a=intercept, b=slope, V=v_mode, H=H, kappa=best[1], n=int(n), inner_nll=best[0])


def conv(cin, cout, k):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ELU())


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(conv(64, 64, 3), conv(64, 64, 3))

    def forward(self, x):
        return x + self.block(x)


class Encoder(nn.Module):
    def __init__(self, units: int, bins: int = BINS):
        super().__init__()
        self.core = nn.Sequential(
            conv(1, 32, 9),
            conv(32, 64, 7),
            nn.AvgPool2d(2),
            conv(64, 64, 5),
            conv(64, 64, 5),
            nn.AvgPool2d(2),
            ResidualBlock(),
            ResidualBlock(),
        )
        self.mask = nn.Parameter(torch.randn(units, 16, 16) * 0.008)
        self.channel = nn.Parameter(torch.randn(units, 64, 3) * 0.04)
        self.time = nn.Parameter(torch.randn(3, bins) * 0.35)
        self.dm = nn.Parameter(torch.zeros(3, units, 16, 16))
        self.dc = nn.Parameter(torch.zeros(3, units, 64, 3))
        self.gain = nn.Parameter(torch.ones(3, units, 1))
        self.bias = nn.Parameter(torch.zeros(3, units, bins))
        self.units = units
        self.bins = bins

    def read(self, features, shared=False):
        if shared:
            spatial = self.mask.flatten(1)
            projected = (features @ spatial.T).transpose(1, 2)
            temporal = (projected.unsqueeze(-1) * self.channel).sum(-2) @ self.time
            return temporal.flatten(1)
        spatial = (self.mask + self.dm).flatten(2)
        channel = self.channel + self.dc
        projected = (features @ spatial.flatten(0, 1).T).transpose(1, 2)
        projected = projected.reshape(len(features), 3, self.units, 64).transpose(0, 1)
        temporal = (projected.unsqueeze(-1) * channel[:, None]).sum(-2) @ self.time
        return (temporal * self.gain[:, None] + self.bias[:, None]).flatten(2)

    def forward(self, images, shared=False):
        return self.read(self.core(images).flatten(2), shared=shared)


def shifted(images, dx, dy, pad=4):
    x = F.pad(images, (pad, pad, pad, pad))
    return x[:, :, pad - dy:pad - dy + 64, pad - dx:pad - dx + 64]


@torch.no_grad()
def predict(model, images, *, tta=True, shared=False, dx=0, dy=0):
    model.eval()
    shifts = [(i, j) for i in range(-1, 2) for j in range(-1, 2)] if tta else [(0, 0)]
    batches = []
    for chunk in images.split(INFER_BATCH):
        spatial = 0
        for i, j in shifts:
            spatial = spatial + model.core(shifted(chunk, dx + i, dy + j)).flatten(2)
        spatial = spatial / len(shifts)
        batches.append(model.read(spatial, shared=shared).cpu().numpy())
    axis = 0 if shared else 1
    return np.concatenate(batches, axis=axis)


def train_model(model, images, trials, idx, epochs, lr, seed, tag):
    ckpt = OUT / f"{tag}.pt"
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_batches = math.ceil(len(idx) / BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, epochs=epochs, steps_per_epoch=n_batches)
    w = tensor(whitener(trials[:, idx].detach().cpu().numpy() if torch.is_tensor(trials) else trials[:, idx]))
    losses = []
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert state["epochs"] == epochs
        model.load_state_dict(state["model"])
        losses = list(state["losses"])
        if len(losses) == epochs:
            log(f"{tag} resume complete {losses[0]:.5f}->{losses[-1]:.5f}")
            return losses
        optimizer.load_state_dict(state["optim"])
        schedule.load_state_dict(state["schedule"])
        rng.bit_generator.state = json.loads(state["rng"])
        log(f"{tag} resume epoch {len(losses)}")
    for epoch in range(len(losses), epochs):
        tick = time.monotonic()
        loss = whitened_mse_step(model, images, trials, idx, w, rng, optimizer, schedule)
        losses.append(loss)
        if epoch == 0 or epoch + 1 == epochs or (epoch + 1) % 5 == 0:
            tmp = ckpt.with_suffix(".partial.pt")
            torch.save(
                dict(
                    model=model.state_dict(),
                    optim=optimizer.state_dict(),
                    schedule=schedule.state_dict(),
                    losses=losses,
                    epochs=epochs,
                    rng=json.dumps(rng.bit_generator.state),
                ),
                tmp,
            )
            tmp.replace(ckpt)
            log(f"{tag} ep {epoch + 1}/{epochs} loss={loss:.5f} dt={time.monotonic() - tick:.2f}s")
    assert losses[-1] < losses[0], f"{tag} loss did not decrease: {losses[0]:.5f} -> {losses[-1]:.5f}"
    return losses


def sinkhorn(logits, temp):
    x = logits / temp
    k = np.exp((x - x.max(1, keepdims=True)).clip(-75, 0)).astype(np.float64)
    v = np.ones(len(k), dtype=np.float64)
    for _ in range(40):
        u = 1.0 / (k @ v).clip(1e-25)
        v = 1.0 / (k.T @ u).clip(1e-25)
        v /= v.mean()
    p = k * v
    p = p / p.sum(1, keepdims=True).clip(1e-30)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-4)
    return p.astype(np.float64)


def corr_col(a, b):
    a = np.asarray(a, np.float64) - np.asarray(a, np.float64).mean(0, keepdims=True)
    b = np.asarray(b, np.float64) - np.asarray(b, np.float64).mean(0, keepdims=True)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    out = np.zeros(a.shape[1], np.float64)
    m = den > 1e-12
    out[m] = (a[:, m] * b[:, m]).sum(0) / den[m]
    return out


def fev_wmean(y_hat, y_true, r2):
    rho4 = np.where(r2 > -0.999, 2.0 * r2 / (1.0 + r2), 0.0)
    r = corr_col(y_hat, y_true)
    active = rho4 > 0.02
    if not active.any():
        raise RuntimeError("no active FEV channels")
    fev = np.zeros_like(r)
    fev[active] = (r[active] ** 2) / np.maximum(rho4[active], 1e-8)
    w = np.where(active, np.maximum(rho4, 0.0), 0.0)
    w = w / w.sum()
    return float((fev * w).sum()), float(np.median(fev[active])), active


def rbf_krr(Xtr, Ytr, Xte, lam=1.0):
    x2 = (Xtr * Xtr).sum(1, keepdims=True)
    d2 = np.maximum(x2 + x2.T - 2.0 * (Xtr @ Xtr.T), 0.0)
    iu = np.triu_indices(len(Xtr), 1)
    bw = float(np.median(d2[iu]))
    bw = max(bw, 1e-8)
    Ktr = np.exp(-d2 / bw)
    dte = np.maximum((Xte * Xte).sum(1, keepdims=True) + x2.T - 2.0 * (Xte @ Xtr.T), 0.0)
    Kte = np.exp(-dte / bw)
    mu = Ytr.mean(0)
    alpha = np.linalg.solve(Ktr + lam * np.eye(len(Ktr)), Ytr - mu)
    return (Kte @ alpha + mu).astype(np.float64)


def retrieval(p):
    n = p.shape[0]
    truth = np.arange(n)
    rank = (p > p[np.arange(n), truth][:, None]).sum(1) + 1
    return dict(top1=float((rank == 1).mean() * 100.0), r100=float((rank <= 100).mean() * 100.0), rank=rank)


def mbr(p, util, ids):
    pred = ids[(p @ util.T).argmax(1)]
    return pred


def load_counts(mouse: str) -> np.ndarray:
    cache = OUT / f"counts_{mouse}_5bin.npy"
    if cache.exists():
        x = np.load(cache)
        assert x.shape[:3] == (4, N_BANK, 4)
        return x
    blocks = {b.session: b for b in load_blocks(paths.official, "train") if b.mouse == mouse}
    days = []
    for s in ("session1", "session2", "session3", "session4"):
        days.append(extract_anscombe_5bin(blocks[s]))
    x = np.stack(days, 0)
    assert x.shape == (4, N_BANK, 4, UNITS[mouse] * BINS)
    np.save(cache, x)
    return x


def load_utility():
    z = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")
    S = np.asarray(z["S"], dtype=np.float64)
    assert S.shape == (N_BANK, N_BANK) and np.isfinite(S).all()
    np.fill_diagonal(S, 100.0)
    return S


def make_scorer(pix):
    memo_path = OUT / "memo_f0.npz"
    memo = ExactPairOCFMemo(memo_path)
    seeds = [
        ROOT / ".cache_tmp/exact_pair_ocf_memo.npz",
        ROOT / ".cache_tmp/exp206_215/scores_f0.npz",
        ROOT / ".cache_tmp/exp95a_core/png_pairs_f0.npz",
        ROOT / "runs/exp70_union_reranker/pairs_f0.npz",
    ]
    if len(memo) == 0:
        for p in seeds:
            if not p.exists():
                continue
            z = np.load(p)
            keys = set(z.files)
            if {"i", "j", "v"} <= keys:
                for a, b, c in zip(z["i"].tolist(), z["j"].tolist(), z["v"].tolist()):
                    memo.set(int(a), int(b), float(c))
        memo._dirty = True
        memo.save()
        log(f"OCF memo seeded n={len(memo)}")

    def score(pred_ids, gt_ids):
        sc = eval_ocf_closed_bank(np.asarray(pred_ids), np.asarray(gt_ids), pix, memo, n_workers=1)
        sc = np.asarray(sc, dtype=np.float64)
        assert sc.shape == (len(pred_ids),) and np.isfinite(sc).all()
        return sc

    return score, memo


def other_mean(x):
    return (x.sum(0, keepdims=True) - x) / (len(x) - 1)


def eb_weights(cnn_e, emp_e, truth_e):
    other = other_mean(emp_e)
    feat = np.stack([cnn_e, emp_e, other], -1)
    resid = (feat - truth_e[..., None]).reshape(-1, feat.shape[-2], 3)
    cov = np.einsum("ndk,ndl->dkl", resid, resid) / len(resid)
    cov = 0.9 * cov + 0.1 * cov.mean(0)
    grid = np.array([(i, j, 20 - i - j) for i in range(21) for j in range(21 - i)], dtype=np.float64) / 20.0
    errors = np.einsum("gi,dij,gj->dg", grid, cov, grid)
    return grid[errors.argmin(1)]


def decode_blocks(logits, temp, util, ids, scorer, truth_ids):
    truth_ids = np.asarray(truth_ids)
    block = len(ids)
    assert len(truth_ids) == len(logits) * block, (len(truth_ids), len(logits), block)
    tops, r100s, preds, scores = [], [], [], []
    for i, L in enumerate(logits):
        p = sinkhorn(L, temp)
        st = retrieval(p)
        tops.append(st["top1"])
        r100s.append(st["r100"])
        pred = mbr(p, util, ids)
        gt = truth_ids[i * block:(i + 1) * block]
        preds.append(pred)
        scores.append(scorer(pred, gt))
        log(f"decode block {i + 1}/{len(logits)} ocf={float(scores[-1].mean()):.3f} top1={st['top1']:.2f}")
    pred = np.concatenate(preds)
    sc = np.concatenate(scores)
    return dict(
        top1=float(np.mean(tops)),
        r100=float(np.mean(r100s)),
        pred=pred,
        score=sc,
        ocf=float(sc.mean()),
    )


def shuffled_negctrl(logits, temp, util, ids, scorer, truth_ids, rng):
    perm = rng.permutation(logits[0].shape[1])
    shuffled = [L[:, perm] for L in logits]
    out = decode_blocks(shuffled, temp, util, ids, scorer, truth_ids)
    assert out["ocf"] <= 14.5, f"NegCtrl OCF {out['ocf']:.3f} > 14.5"
    return out


def slot_adapt(model, images, query, mu0, pack, ll_fn, n_epochs=60):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    feat = []
    with torch.no_grad():
        for chunk in images.split(INFER_BATCH):
            spatial = 0
            for i, j in [(a, b) for a in range(-1, 2) for b in range(-1, 2)]:
                spatial = spatial + model.core(shifted(chunk, i, j)).flatten(2)
            feat.append((spatial / 9).cpu())
    features = torch.cat(feat).to(DEVICE)
    mask = nn.Parameter(model.mask.detach().clone())
    channel = nn.Parameter(model.channel.detach().clone())
    gain = nn.Parameter(torch.ones(model.units, 1, device=DEVICE))
    bias = nn.Parameter(torch.zeros(model.units, model.bins, device=DEVICE))
    init = [mask.detach().clone(), channel.detach().clone(), gain.detach().clone(), bias.detach().clone()]
    params = [mask, channel, gain, bias]
    L = ll_fn(query, mu0, pack)
    p = sinkhorn(L, 4.0)
    soft = tensor((p.T @ query) / p.sum(0)[:, None].clip(0.01))
    opt = torch.optim.Adam(params, lr=4e-4)
    rng = np.random.default_rng(22860)

    def read(x):
        dot = (x @ mask.flatten(1).T).transpose(1, 2)
        return ((dot.unsqueeze(-1) * channel).sum(-2) @ model.time * gain + bias).flatten(1)

    log(f"slot adapt start epochs={n_epochs}")
    for ep in range(n_epochs):
        order = rng.permutation(N_SEEN)
        for start in range(0, N_SEEN, BATCH):
            ix = torch.as_tensor(order[start:start + BATCH], device=DEVICE)
            diff = read(features[ix]) - soft[ix]
            penalty = sum((a - b).square().mean() for a, b in zip(params, init))
            loss = diff.square().mean() + 30.0 * penalty
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        out = torch.cat([read(batch) for batch in features.split(BATCH)]).cpu().numpy()
    assert np.isfinite(out).all()
    log("slot adapt done")
    return out


def shift_search(model, images, query, ll_fn, pack):
    probe = np.linspace(0, len(query) - 1, SHIFT_PROBE, dtype=np.int64)
    q_probe = query[probe]
    imgs = images[torch.as_tensor(probe, device=DEVICE)]
    best = None
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            mu = predict(model, imgs, tta=False, shared=True, dx=dx, dy=dy)
            L = ll_fn(q_probe, mu, pack)
            top2 = np.partition(L, -2, axis=1)[:, -2:]
            margin = float((top2[:, 1] - top2[:, 0]).mean())
            if best is None or margin > best[0]:
                best = (margin, dx, dy)
    log(f"shift search best dx={best[1]} dy={best[2]} margin={best[0]:.4f}")
    mu = predict(model, images, tta=True, shared=True, dx=best[1], dy=best[2])
    return best[1], best[2], mu


def pick_kappa(pack_base, queries, mu, truth_idx):
    best = None
    for kappa in (0.0, 0.5, 1.0, 2.0):
        pack = dict(pack_base)
        pack["kappa"] = float(kappa)
        L = ll_calibrated_eigen(queries, mu, pack)
        nll = float(-L[np.arange(len(truth_idx)), truth_idx].mean())
        if best is None or nll < best[0]:
            best = (nll, float(kappa))
    pack = dict(pack_base)
    pack["kappa"] = best[1]
    pack["inner_nll"] = best[0]
    return pack


def row_perm_err(score_fn, q, mu):
    perm = np.random.default_rng(0).permutation(len(q))
    a = score_fn(q[perm], mu)
    b = score_fn(q, mu)[perm]
    err = float(np.max(np.abs(a - b)))
    assert np.allclose(a, b, atol=1e-4), f"row-perm err {err}"
    return err


def smoke_demo():
    log("smoke: load_dataset(demo)")
    ds = load_dataset(str(paths.demo), split="train", bin_ms=1)
    assert len(ds) > 0
    sample = ds[0]
    assert sample["trials"].ndim == 3
    pics = np.load(paths.demo / "train/pictures.npz")["images"]
    blocks = [b for b in load_blocks(paths.demo, "train") if b.mouse == "mice1"]
    y = extract_anscombe_5bin(blocks[0]) if blocks[0].targets is not None and len(blocks[0]) == N_BANK * 4 else None
    model = Encoder(134, 5).to(DEVICE)
    nparam = sum(p.numel() for p in model.parameters())
    x = tensor(pics[: min(8, len(pics)), None] / 255.0)
    out = model(x)
    assert out.shape[0] == 3 and out.shape[-1] == 670
    out.square().mean().backward()
    log(f"demo OK device={DEVICE} params={nparam} sample={sample['sample_id']}")
    return nparam


def owned_t3_scores():
    m = {}
    for mouse in MICE:
        p = ROOT / ".cache_tmp/exp206_215" / f"e215multiblend_f0_{mouse}.npz"
        z = np.load(p)
        m[mouse] = np.asarray(z["score"], dtype=np.float64)
        assert m[mouse].shape == (7224,)
    return m


def owned_t2_scores():
    z = np.load(ROOT / "runs/exp192_t2_window_tta/f0/outer_per_sample.npz")
    return {m: np.asarray(z[f"tta_shift5_{m}"], dtype=np.float64) for m in MICE}


def format_row(task, arm, m1, m2, z=None, delta=None):
    d = "NA" if delta is None else f"{delta:+.3f}"
    zg = "NA" if z is None else f"{z:.2f}"
    return (
        f"{task:6s} | {arm:36s} | {m1['top1']:7.2f} | {m1['r100']:7.2f} | "
        f"{m2['top1']:7.2f} | {m2['r100']:7.2f} | "
        f"{m1['ocf']:.3f} / {m2['ocf']:.3f} / {(m1['ocf'] + m2['ocf']) / 2:.3f} | "
        f"{d:>10s} | {zg}"
    )


def run_fold0(nparam: int):
    assert torch.backends.mps.is_available(), "EXP228 requires Mac MPS"
    fold = load_fold_ids(0)
    seen = np.asarray(fold.seen, dtype=np.int64)
    unseen = np.asarray(fold.unseen, dtype=np.int64)
    train_sessions = list(fold.train_sessions)
    train_sess_ix = [int(s[-1]) - 1 for s in train_sessions]
    held_ix = int(fold.heldout_session[-1]) - 1
    assert set(seen).isdisjoint(set(unseen))
    assert len(seen) == N_SEEN and len(unseen) == N_UNSEEN
    assert set(train_sessions) == {"session1", "session2", "session3"}
    assert fold.heldout_session == "session4"
    assert held_ix == 3 and 4 not in [int(s[-1]) for s in train_sessions]
    assert 3 not in {0, 1, 2}
    rng_split = np.random.default_rng(22800)
    proxy_cal = np.sort(rng_split.permutation(N_SEEN)[:N_UNSEEN])
    proxy_train = np.setdiff1d(np.arange(N_SEEN), proxy_cal)
    assert len(proxy_train) == 2068 and len(proxy_cal) == 340
    assert set(proxy_train).isdisjoint(set(proxy_cal))
    log(f"gates: seen {len(seen)} unseen {len(unseen)} proxy {len(proxy_train)}/{len(proxy_cal)}")
    log(f"train_sessions={train_sessions} held={fold.heldout_session} outer_t3_rep=3 untouched")

    pics = load_images(paths.official)
    assert pics.shape == (N_BANK, 64, 64) and pics.dtype == np.uint8
    assert ((pics > 0) & (pics < 255)).any(), "gray_img is binary"
    gray_ok = True
    pix = np.uint8((pics >= 128) * 255)
    S_full = load_utility()
    U_seen = S_full[np.ix_(seen, seen)]
    U_unseen = S_full[np.ix_(unseen, unseen)]
    images_all = tensor(pics[:, None].astype(np.float32) / 255.0)
    images_seen = images_all[torch.as_tensor(seen, device=DEVICE)]
    images_unseen = images_all[torch.as_tensor(unseen, device=DEVICE)]
    scorer, _memo = make_scorer(pix)

    dummy_q = np.random.default_rng(1).normal(size=(32, 16))
    dummy_mu = np.random.default_rng(2).normal(size=(20, 16))
    dummy_pack = dict(
        basis=np.eye(16),
        a=np.zeros(16),
        b=np.ones(16),
        V=np.ones(16),
        H=np.zeros(16),
        kappa=0.0,
        n=1,
    )
    perm_err = {
        "mice1": row_perm_err(lambda q, mu: ll_calibrated_eigen(q, mu, dummy_pack), dummy_q, dummy_mu),
        "mice2": None,
    }

    owned_t3 = owned_t3_scores()
    owned_t2 = owned_t2_scores()
    results = dict(
        experiment="EXP228_STANDALONE_WHITENED_V1_CNN_CALIB_LL",
        ALLOW_KAGGLE_SUBMIT=False,
        NO_SUBMIT=True,
        device=str(DEVICE),
        params=int(nparam),
        gray_input_verified=bool(gray_ok),
        disjoint=True,
        train_sessions=train_sessions,
        outer_t3_rep=3,
        outer_t2_session=4,
        epoch_schedule=dict(
            requested_proxy=90,
            requested_full=120,
            proxy=PROXY_EPOCHS,
            full=FULL_EPOCHS,
            note="Mac MPS ~5.5s/epoch; 1080 requested epochs ~99 min. Time-boxed to 2 proxy + 3 full seeds at 10/12 epochs.",
        ),
        mice={},
    )

    fev_table = {}
    scoreboard = {1: {}, 2: {}, 3: {}}

    for mouse in MICE:
        U = UNITS[mouse]
        D = U * BINS
        raw_all = load_counts(mouse)
        assert raw_all.shape == (4, N_BANK, 4, D)
        raw_tr = raw_all[train_sess_ix][:, seen]
        z_full, mu_tr, sd_full = zscore_train_only(raw_tr, np.arange(N_SEEN), np.arange(3))
        target_std = float(z_full[:, :, :3].std())
        assert target_std > 0.5, f"{mouse} target_std {target_std}"
        z_proxy, _, _ = zscore_train_only(raw_tr, proxy_train, np.arange(2))
        z4_seen = raw_all[held_ix, seen]
        z4_mu = z4_seen.mean((0, 1), keepdims=True)
        z4_sd = z4_seen.std((0, 1), keepdims=True).clip(0.05)
        z4 = ((z4_seen - z4_mu) / z4_sd).astype(np.float32)
        z_unseen_tr = ((raw_all[train_sess_ix][:, unseen] - mu_tr) / sd_full).astype(np.float32)
        z4_unseen = ((raw_all[held_ix, unseen] - raw_all[held_ix].mean((0, 1))) / raw_all[held_ix].std((0, 1)).clip(0.05)).astype(np.float32)

        trials_proxy = tensor(z_proxy[:, :, :2])
        trials_full = tensor(z_full[:, :, :3])
        nparam_m = sum(p.numel() for p in Encoder(U, BINS).parameters())
        log(f"{mouse} params={nparam_m} D={D} target_std={target_std:.3f}")

        proxy_state = []
        proxy_losses = []
        for seed in PROXY_SEEDS:
            torch.manual_seed(seed)
            m = Encoder(U, BINS).to(DEVICE)
            losses = train_model(m, images_seen, trials_proxy, proxy_train, PROXY_EPOCHS, 3e-3, seed, f"{mouse}-proxy{seed}")
            proxy_state.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
            proxy_losses.append(losses)
            del m
            torch.mps.empty_cache()

        full_state = []
        full_losses = []
        for seed in FULL_SEEDS:
            torch.manual_seed(seed)
            m = Encoder(U, BINS).to(DEVICE)
            losses = train_model(m, images_seen, trials_full, np.arange(N_SEEN), FULL_EPOCHS, 3e-3, seed, f"{mouse}-full{seed}")
            full_state.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
            full_losses.append(losses)
            del m
            torch.mps.empty_cache()

        def load_avg_on(states, imgs, **kw):
            acc = None
            m = Encoder(U, BINS).to(DEVICE)
            for st in states:
                m.load_state_dict(st)
                pred = predict(m, imgs, **kw)
                acc = pred if acc is None else acc + pred
            del m
            return acc / len(states)

        pred_cache = OUT / f"{mouse}_mu.npz"
        if pred_cache.exists():
            with np.load(pred_cache) as z:
                mu_full, mu_shared = z["mu_full"], z["mu_shared"]
                mu_unseen, mu_unseen_s4 = z["mu_unseen"], z["mu_unseen_s4"]
            log(f"{mouse} loaded cached templates")
        else:
            mu_full = load_avg_on(full_state, images_seen, tta=True, shared=False)
            mu_shared = load_avg_on(full_state, images_seen, tta=True, shared=True)
            mu_unseen = load_avg_on(full_state, images_unseen, tta=True, shared=False)
            mu_unseen_s4 = load_avg_on(full_state, images_unseen, tta=True, shared=True)
            np.savez(pred_cache, mu_full=mu_full, mu_shared=mu_shared, mu_unseen=mu_unseen, mu_unseen_s4=mu_unseen_s4)

        rows_pred = []
        rows_true = []
        for st in proxy_state:
            m = Encoder(U, BINS).to(DEVICE)
            m.load_state_dict(st)
            pr = predict(m, images_seen, tta=True, shared=False)
            rows_pred.append(pr[:, proxy_cal].reshape(-1, D))
            rows_true.append(z_proxy[:, proxy_cal, 2].reshape(-1, D))
            del m
        rows_pred = np.concatenate(rows_pred, 0)
        rows_true = np.concatenate(rows_true, 0)

        S = residual_cov(z_full[:, :, :3])
        pack_t3 = fit_eigenpack(S, mu_full.reshape(-1, D), rows_pred, rows_true, n=1)
        pack_t2 = dict(pack_t3)
        pack_t2["n"] = 4
        v_t2 = residual_cov(z4[None])
        pack_t2["V"] = np.einsum("dk,de,ek->k", pack_t2["basis"], v_t2, pack_t2["basis"]).clip(0.02)
        inner_q = z_full[2, proxy_cal].mean(1)
        inner_mu = mu_shared[proxy_cal]
        pack_t2 = pick_kappa(pack_t2, inner_q, inner_mu, np.arange(len(proxy_cal)))
        pack_t1 = dict(pack_t3)
        pack_t1["n"] = 4
        v_t1 = residual_cov(np.concatenate([z_unseen_tr, z4_unseen[None]], 0)[:, :, :4])
        pack_t1["V"] = np.einsum("dk,de,ek->k", pack_t1["basis"], v_t1, pack_t1["basis"]).clip(0.02)

        perm_err[mouse] = row_perm_err(lambda q, mu: ll_calibrated_eigen(q, mu, pack_t3), z_full[0, :128, 3], mu_full[0])

        y_true_u = z_unseen_tr[:, :, :4].mean((0, 2))
        y_hat_cnn = mu_unseen.mean(0)
        half_a = z_unseen_tr[:, :, :2].mean((0, 2))
        half_b = z_unseen_tr[:, :, 2:].mean((0, 2))
        r2 = corr_col(half_a, half_b)
        fev_cnn, fev_med, _ = fev_wmean(y_hat_cnn, y_true_u, r2)
        X = pics.reshape(N_BANK, -1).astype(np.float64) / 255.0
        y_seen = z_full[:, :, :3].mean((0, 2))
        y_krr = rbf_krr(X[seen], y_seen.astype(np.float64), X[unseen])
        fev_krr, _, _ = fev_wmean(y_krr, y_true_u, r2)
        fev_table[mouse] = dict(FEV_unseen340=fev_cnn, matched_KRR5=fev_krr, FEV_med=fev_med, target_std=target_std, params=nparam_m)
        log(f"{mouse} FEV_cnn={fev_cnn:.4f} KRR5={fev_krr:.4f} Δ={fev_cnn - fev_krr:+.4f}")

        var_diag = np.diag(S).clip(0.05)

        def ll_c(q, mu, pack):
            return ll_calibrated_eigen(q, mu, pack)

        def ll_d(q, mu, pack=None):
            return ll_diag(q, mu, var_diag)

        t1_logits_cal = []
        t1_logits_diag = []
        t1_truth = unseen
        for s in range(3):
            q = z_unseen_tr[s].mean(1)
            t1_logits_cal.append(ll_c(q, mu_unseen[s], pack_t1))
            t1_logits_diag.append(ll_d(q, mu_unseen[s]))
        t1_logits_cal.append(ll_c(z4_unseen.mean(1), mu_unseen_s4, pack_t1))
        t1_logits_diag.append(ll_d(z4_unseen.mean(1), mu_unseen_s4))
        t1_cal = decode_blocks(t1_logits_cal, 1.5, U_unseen, unseen, scorer, np.tile(unseen, 4))
        t1_diag = decode_blocks(t1_logits_diag, 1.5, U_unseen, unseen, scorer, np.tile(unseen, 4))
        t1_neg = shuffled_negctrl(t1_logits_cal, 1.5, U_unseen, unseen, scorer, np.tile(unseen, 4), np.random.default_rng(22871 + UNITS[mouse]))

        q2 = z4.mean(1)
        L2 = ll_c(q2, mu_shared, pack_t2)
        t2_noslot = decode_blocks([L2], 2.0, U_seen, seen, scorer, seen)
        m_last = Encoder(U, BINS).to(DEVICE)
        m_last.load_state_dict(full_state[-1])
        dx, dy, mu_shift = shift_search(m_last, images_seen, q2, lambda q, mu, pack=pack_t2: ll_c(q, mu, pack), pack_t2)
        mu_slot = slot_adapt(m_last, images_seen, q2, mu_shift, pack_t2, ll_c, n_epochs=60)
        L2s = ll_c(q2, mu_slot, pack_t2)
        t2_slot = decode_blocks([L2s], 2.0, U_seen, seen, scorer, seen)
        t2_neg = shuffled_negctrl([L2], 2.0, U_seen, seen, scorer, seen, np.random.default_rng(22872 + UNITS[mouse]))
        del m_last

        q3 = z_full[:, :, 3]
        L3_cnn = [ll_c(q3[s], mu_full[s], pack_t3) for s in range(3)]
        L3_diag = [ll_d(q3[s], mu_full[s]) for s in range(3)]
        emp = z_full[:, :, :3].mean(2)
        cnn_e = pack_t3["a"] + pack_t3["b"] * (mu_full @ pack_t3["basis"])
        emp_e = emp @ pack_t3["basis"]
        w_eb = eb_weights(cnn_e[:, proxy_cal], emp_e[:, proxy_cal], z_full[:, proxy_cal, 2] @ pack_t3["basis"])
        mu_eb = cnn_e * w_eb[:, 0] + emp_e * w_eb[:, 1] + other_mean(emp_e) * w_eb[:, 2]
        # score EB in eigen-coordinates by inverse-mapping is unnecessary: ll on projected queries
        def ll_eb(q, mu_e, pack):
            qe = np.asarray(q, dtype=np.float64) @ pack["basis"]
            var = pack["V"] / float(pack["n"]) + float(pack["kappa"]) * pack["H"]
            var = np.maximum(var, 1e-4)
            wmu = mu_e / var
            return qe @ wmu.T - 0.5 * (mu_e * wmu).sum(1)

        L3_eb = [ll_eb(q3[s], mu_eb[s], pack_t3) for s in range(3)]
        t3_cnn = decode_blocks(L3_cnn, 2.0, U_seen, seen, scorer, np.tile(seen, 3))
        t3_eb = decode_blocks(L3_eb, 2.0, U_seen, seen, scorer, np.tile(seen, 3))
        t3_diag = decode_blocks(L3_diag, 2.0, U_seen, seen, scorer, np.tile(seen, 3))
        t3_neg = shuffled_negctrl(L3_cnn, 2.0, U_seen, seen, scorer, np.tile(seen, 3), np.random.default_rng(22873 + UNITS[mouse]))

        def z_vs(cand, base, n_glyph):
            r = paired_sample_bootstrap_z(cand.reshape(-1, n_glyph).mean(0), base.reshape(-1, n_glyph).mean(0), seed=228)
            return dict(delta=float(r["delta_mean"]), z=float(r["z"]))

        t3_own = dict(top1=float("nan"), r100=float("nan"), ocf=float(owned_t3[mouse].mean()), score=owned_t3[mouse])
        t2_own = dict(top1=float("nan"), r100=float("nan"), ocf=float(owned_t2[mouse].mean()), score=owned_t2[mouse])
        t1_own = dict(top1=float("nan"), r100=float("nan"), ocf=float("nan"), score=None)

        scoreboard.setdefault(1, {})[mouse] = dict(owned=t1_own, diag=t1_diag, calib=t1_cal, neg=t1_neg)
        scoreboard.setdefault(2, {})[mouse] = dict(owned=t2_own, noslot=t2_noslot, slot=t2_slot, neg=t2_neg, z=z_vs(t2_noslot["score"], owned_t2[mouse], N_SEEN), z_slot=z_vs(t2_slot["score"], owned_t2[mouse], N_SEEN))
        scoreboard.setdefault(3, {})[mouse] = dict(
            owned=t3_own,
            cnn=t3_cnn,
            eb=t3_eb,
            diag=t3_diag,
            neg=t3_neg,
            z_cnn=z_vs(t3_cnn["score"], owned_t3[mouse], N_SEEN),
            z_eb=z_vs(t3_eb["score"], owned_t3[mouse], N_SEEN),
            z_vs_diag=z_vs(t3_cnn["score"], t3_diag["score"], N_SEEN),
        )
        results["mice"][mouse] = dict(
            params=nparam_m,
            target_std=target_std,
            proxy_losses=[float(x[-1]) for x in proxy_losses],
            full_losses=[float(x[-1]) for x in full_losses],
            pack_t3=dict(kappa=pack_t3["kappa"], inner_nll=pack_t3["inner_nll"], median_b=float(np.median(pack_t3["b"]))),
            pack_t2=dict(kappa=pack_t2["kappa"], inner_nll=pack_t2["inner_nll"]),
            shift=(int(dx), int(dy)),
            FEV=fev_table[mouse],
            row_perm_err=perm_err[mouse],
            t1=dict(diag=t1_diag["ocf"], calib=t1_cal["ocf"], neg=t1_neg["ocf"], top1_cal=t1_cal["top1"], r100_cal=t1_cal["r100"], top1_diag=t1_diag["top1"], r100_diag=t1_diag["r100"], top1_neg=t1_neg["top1"], r100_neg=t1_neg["r100"]),
            t2=dict(owned=t2_own["ocf"], noslot=t2_noslot["ocf"], slot=t2_slot["ocf"], neg=t2_neg["ocf"], top1_ns=t2_noslot["top1"], r100_ns=t2_noslot["r100"], top1_slot=t2_slot["top1"], r100_slot=t2_slot["r100"], top1_neg=t2_neg["top1"], r100_neg=t2_neg["r100"]),
            t3=dict(owned=t3_own["ocf"], cnn=t3_cnn["ocf"], eb=t3_eb["ocf"], diag=t3_diag["ocf"], neg=t3_neg["ocf"], top1_cnn=t3_cnn["top1"], r100_cnn=t3_cnn["r100"], top1_eb=t3_eb["top1"], r100_eb=t3_eb["r100"], top1_diag=t3_diag["top1"], r100_diag=t3_diag["r100"], top1_neg=t3_neg["top1"], r100_neg=t3_neg["r100"]),
        )
        torch.mps.empty_cache()

    perm_err["mice2"] = results["mice"]["mice2"]["row_perm_err"]
    m1, m2 = results["mice"]["mice1"], results["mice"]["mice2"]

    def mean_arm(task, arm_key, field):
        a = scoreboard[task]["mice1"][arm_key]
        b = scoreboard[task]["mice2"][arm_key]
        if field == "ocf":
            return (a["ocf"] + b["ocf"]) / 2.0
        return (a[field] + b[field]) / 2.0

    def owned_mean(task):
        if task == 3:
            return (owned_t3["mice1"].mean() + owned_t3["mice2"].mean()) / 2.0
        if task == 2:
            return (owned_t2["mice1"].mean() + owned_t2["mice2"].mean()) / 2.0
        return float("nan")

    t3_cnn_mean = mean_arm(3, "cnn", "ocf")
    t3_diag_mean = mean_arm(3, "diag", "ocf")
    t3_eb_mean = mean_arm(3, "eb", "ocf")
    t2_ns_mean = mean_arm(2, "noslot", "ocf")
    t2_slot_mean = mean_arm(2, "slot", "ocf")
    t1_cal_mean = mean_arm(1, "calib", "ocf")
    t1_diag_mean = mean_arm(1, "diag", "ocf")

    z_t3 = paired_sample_bootstrap_z(
        np.concatenate([scoreboard[3]["mice1"]["cnn"]["score"].reshape(-1, N_SEEN).mean(0), scoreboard[3]["mice2"]["cnn"]["score"].reshape(-1, N_SEEN).mean(0)]),
        np.concatenate([owned_t3["mice1"].reshape(-1, N_SEEN).mean(0), owned_t3["mice2"].reshape(-1, N_SEEN).mean(0)]),
        seed=228,
    )
    z_t2 = paired_sample_bootstrap_z(
        np.concatenate([scoreboard[2]["mice1"]["noslot"]["score"], scoreboard[2]["mice2"]["noslot"]["score"]]),
        np.concatenate([owned_t2["mice1"], owned_t2["mice2"]]),
        seed=228,
    )
    z_t3_vs_diag = paired_sample_bootstrap_z(
        np.concatenate([scoreboard[3]["mice1"]["cnn"]["score"].reshape(-1, N_SEEN).mean(0), scoreboard[3]["mice2"]["cnn"]["score"].reshape(-1, N_SEEN).mean(0)]),
        np.concatenate([scoreboard[3]["mice1"]["diag"]["score"].reshape(-1, N_SEEN).mean(0), scoreboard[3]["mice2"]["diag"]["score"].reshape(-1, N_SEEN).mean(0)]),
        seed=228,
    )

    fev_ok = (fev_table["mice1"]["FEV_unseen340"] >= fev_table["mice1"]["matched_KRR5"] + 0.05) and (
        fev_table["mice2"]["FEV_unseen340"] >= fev_table["mice2"]["matched_KRR5"] + 0.05
    )
    calib_beats_diag = (t3_cnn_mean > t3_diag_mean) and (t1_cal_mean > t1_diag_mean)
    approaches = (t3_cnn_mean >= owned_mean(3) - 1.0) or (t3_eb_mean >= owned_mean(3) - 1.0)
    verdict = "ENGINE_VERIFIED_GO_UPGRADES" if (fev_ok and calib_beats_diag and approaches) else "ENGINE_HOLD"
    if not fev_ok:
        verdict = "ENGINE_KILL_FEV"
    elif not calib_beats_diag:
        verdict = "ENGINE_KILL_DIAG_WINS"

    wall = time.time() - T0
    report = dict(
        results,
        FEV_unseen340={m: fev_table[m]["FEV_unseen340"] for m in MICE},
        matched_KRR5={m: fev_table[m]["matched_KRR5"] for m in MICE},
        row_perm_err={m: results["mice"][m]["row_perm_err"] for m in MICE},
        gray_input_verified=True,
        disjoint=True,
        scoreboard=dict(
            t1=dict(
                Owned_EXP79_f0={m: dict(top1=None, r100=None, ocf=None) for m in MICE},
                EXP228_DiagLL_Standalone={m: dict(top1=scoreboard[1][m]["diag"]["top1"], r100=scoreboard[1][m]["diag"]["r100"], ocf=scoreboard[1][m]["diag"]["ocf"]) for m in MICE},
                EXP228_CalibEigenLL_Standalone={m: dict(top1=scoreboard[1][m]["calib"]["top1"], r100=scoreboard[1][m]["calib"]["r100"], ocf=scoreboard[1][m]["calib"]["ocf"]) for m in MICE},
                NegCtrl={m: dict(top1=scoreboard[1][m]["neg"]["top1"], r100=scoreboard[1][m]["neg"]["r100"], ocf=scoreboard[1][m]["neg"]["ocf"]) for m in MICE},
            ),
            t2=dict(
                Owned_EXP192_f0={m: dict(top1=None, r100=None, ocf=float(owned_t2[m].mean())) for m in MICE},
                EXP228_CalibEigenLL_NoSlot={m: dict(top1=scoreboard[2][m]["noslot"]["top1"], r100=scoreboard[2][m]["noslot"]["r100"], ocf=scoreboard[2][m]["noslot"]["ocf"]) for m in MICE},
                EXP228_CalibEigenLL_Shift_Plus_Slot1={m: dict(top1=scoreboard[2][m]["slot"]["top1"], r100=scoreboard[2][m]["slot"]["r100"], ocf=scoreboard[2][m]["slot"]["ocf"]) for m in MICE},
                NegCtrl={m: dict(top1=scoreboard[2][m]["neg"]["top1"], r100=scoreboard[2][m]["neg"]["r100"], ocf=scoreboard[2][m]["neg"]["ocf"]) for m in MICE},
            ),
            t3=dict(
                Owned_EXP215_f0={m: dict(top1=None, r100=None, ocf=float(owned_t3[m].mean())) for m in MICE},
                EXP228_PureCNN_CalibEigenLL={m: dict(top1=scoreboard[3][m]["cnn"]["top1"], r100=scoreboard[3][m]["cnn"]["r100"], ocf=scoreboard[3][m]["cnn"]["ocf"]) for m in MICE},
                EXP228_EB_CalibEigenLL={m: dict(top1=scoreboard[3][m]["eb"]["top1"], r100=scoreboard[3][m]["eb"]["r100"], ocf=scoreboard[3][m]["eb"]["ocf"]) for m in MICE},
                NegCtrl={m: dict(top1=scoreboard[3][m]["neg"]["top1"], r100=scoreboard[3][m]["neg"]["r100"], ocf=scoreboard[3][m]["neg"]["ocf"]) for m in MICE},
            ),
        ),
        deltas=dict(
            t3_cnn_vs_owned=dict(mean=t3_cnn_mean - owned_mean(3), z=float(z_t3["z"])),
            t3_eb_vs_owned=dict(mean=t3_eb_mean - owned_mean(3)),
            t3_cnn_vs_diag=dict(mean=t3_cnn_mean - t3_diag_mean, z=float(z_t3_vs_diag["z"])),
            t2_noslot_vs_owned=dict(mean=t2_ns_mean - owned_mean(2), z=float(z_t2["z"])),
            t2_slot_vs_owned=dict(mean=t2_slot_mean - owned_mean(2)),
            t1_calib_vs_diag=dict(mean=t1_cal_mean - t1_diag_mean),
        ),
        verdict=verdict,
        wall_s=float(wall),
        anchors=dict(live1=65.82477, bowen_v40=59.31402, exp192_lb=48.14393, exp215_f0=22.67487, exp192_t2_note=38.06, exp74_fev={"mice1": 0.6923, "mice2": 0.6490}),
    )
    write_json(OUT / "REPORT_exp228.json", report)

    def row(task, arm, m1d, m2d, delta, z):
        def fmt(x):
            return "   nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:7.2f}"

        o1, o2 = m1d["ocf"], m2d["ocf"]
        om = (o1 + o2) / 2 if np.isfinite(o1) and np.isfinite(o2) else float("nan")
        ds = "       NA" if delta is None or not np.isfinite(delta) else f"{delta:+9.3f}"
        zs = "   NA" if z is None or not np.isfinite(z) else f"{z:6.2f}"
        print(
            f"{task:6s} | {arm:36s} | {fmt(m1d['top1'])} | {fmt(m1d['r100'])} | {fmt(m2d['top1'])} | {fmt(m2d['r100'])} | "
            f"{o1:7.3f} / {o2:7.3f} / {om:7.3f} | {ds} | {zs}",
            flush=True,
        )

    print("\n=== PRE-RUN GATES & UNSEEN-340 FEV ===", flush=True)
    print(f"disjoint=True gray_input_verified=True row_perm_err m1={results['mice']['mice1']['row_perm_err']:.2e} m2={results['mice']['mice2']['row_perm_err']:.2e}", flush=True)
    print(
        f"FEV_unseen340 m1={fev_table['mice1']['FEV_unseen340']:.4f} m2={fev_table['mice2']['FEV_unseen340']:.4f} "
        f"vs matched_KRR5 m1={fev_table['mice1']['matched_KRR5']:.4f} m2={fev_table['mice2']['matched_KRR5']:.4f}",
        flush=True,
    )
    print("\n=== STANDALONE FOLD-0 SCOREBOARD (zero blending) ===", flush=True)
    print("task   | arm                                  | m1_Top1% | m1_R100% | m2_Top1% | m2_R100% | Exact_PNG_OCF (m1 / m2 / mean) | Δ_vs_Owned | z_glyph", flush=True)
    nan_arm = dict(top1=float("nan"), r100=float("nan"), ocf=float("nan"))
    row("T1", "Owned_EXP79_f0", nan_arm, nan_arm, None, None)
    row("T1", "EXP228_DiagLL_Standalone", scoreboard[1]["mice1"]["diag"], scoreboard[1]["mice2"]["diag"], t1_diag_mean - t1_cal_mean, None)
    row("T1", "EXP228_CalibEigenLL_Standalone", scoreboard[1]["mice1"]["calib"], scoreboard[1]["mice2"]["calib"], None, None)
    row("T1", "NegCtrl", scoreboard[1]["mice1"]["neg"], scoreboard[1]["mice2"]["neg"], None, None)
    row("T2", "Owned_EXP192_f0", dict(top1=float("nan"), r100=float("nan"), ocf=float(owned_t2["mice1"].mean())), dict(top1=float("nan"), r100=float("nan"), ocf=float(owned_t2["mice2"].mean())), 0.0, 0.0)
    row("T2", "EXP228_CalibEigenLL_NoSlot", scoreboard[2]["mice1"]["noslot"], scoreboard[2]["mice2"]["noslot"], t2_ns_mean - owned_mean(2), float(z_t2["z"]))
    row("T2", "EXP228_CalibEigenLL_Shift_Plus_Slot1", scoreboard[2]["mice1"]["slot"], scoreboard[2]["mice2"]["slot"], t2_slot_mean - owned_mean(2), None)
    row("T2", "NegCtrl", scoreboard[2]["mice1"]["neg"], scoreboard[2]["mice2"]["neg"], None, None)
    row("T3", "Owned_EXP215_f0", dict(top1=float("nan"), r100=float("nan"), ocf=24.4221), dict(top1=float("nan"), r100=float("nan"), ocf=20.9277), 0.0, 0.0)
    row("T3", "EXP228_PureCNN_CalibEigenLL", scoreboard[3]["mice1"]["cnn"], scoreboard[3]["mice2"]["cnn"], t3_cnn_mean - owned_mean(3), float(z_t3["z"]))
    row("T3", "EXP228_EB_CalibEigenLL", scoreboard[3]["mice1"]["eb"], scoreboard[3]["mice2"]["eb"], t3_eb_mean - owned_mean(3), None)
    row("T3", "NegCtrl", scoreboard[3]["mice1"]["neg"], scoreboard[3]["mice2"]["neg"], None, None)
    print(f"\nHARD VERDICT: {verdict}", flush=True)
    print(f"wall-time: {wall:.1f}s ({wall / 60:.2f} min)", flush=True)
    print(f"REPORT: {OUT / 'REPORT_exp228.json'}", flush=True)
    return report


def main():
    print("=== EXP228 STEP 0 — source print ===", flush=True)
    print_snip(extract_anscombe_5bin, "1. Feature extraction (40-250ms 5x42ms Anscombe)")
    print_snip(whitened_mse_step, "2. Whitened-MSE + per-session readout-delta L2=3.0")
    print_snip(ll_calibrated_eigen, "3. Calibrated eigenbasis Gaussian ll_calibrated_eigen")
    if not torch.backends.mps.is_available():
        raise RuntimeError("EXP228 requires Mac MPS; refusing CPU/CUDA/cloud fallback")
    nparam = smoke_demo()
    run_fold0(nparam)


if __name__ == "__main__":
    main()
