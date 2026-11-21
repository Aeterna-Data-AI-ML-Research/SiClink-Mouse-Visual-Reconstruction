"""Spike feature extraction with official-compatible counting + ML transforms.

Official ``SpikeDataset`` (bin_ms) stores **binary presence** {0,1} per bin.
Official ``count_spikes`` stores **integer event counts** then averages over trials.
This module exposes both paths plus VST / temporal bases / whitening.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Iterable, Literal

import numpy as np

TransformName = Literal["raw", "binary", "log1p", "anscombe"]
ModeName = Literal["inductive", "transductive"]

SAMPLE_RATE_HZ = 30_000
WINDOW_MS = 250
WINDOW_SAMPLES = int(SAMPLE_RATE_HZ * WINDOW_MS / 1000)  # 7500


@dataclass
class BlockData:
    mouse: str
    session: str
    split: str
    task: str
    n_units: int
    sample_ids: np.ndarray
    targets: np.ndarray | None
    group_ptr: np.ndarray
    trial_ptr: np.ndarray
    spike_samples: np.ndarray
    unit_index: np.ndarray
    path: Path

    def __len__(self) -> int:
        return len(self.sample_ids)

    def n_trials_per_sample(self) -> np.ndarray:
        return np.diff(self.group_ptr).astype(np.int64)


def load_catalog(root: Path) -> dict:
    return json.loads((Path(root) / "catalog.json").read_text(encoding="utf-8"))


def load_pictures(root: Path) -> np.ndarray:
    with np.load(Path(root) / "train" / "pictures.npz", allow_pickle=False) as z:
        images = z["images"]
    if images.ndim != 3 or images.shape[1:] != (64, 64) or images.dtype != np.uint8:
        raise ValueError("pictures.npz must be uint8 (N,64,64)")
    return images


def load_block(root: Path, entry: dict) -> BlockData:
    path = Path(root) / entry["path"]
    with np.load(path, allow_pickle=False) as z:
        return BlockData(
            mouse=entry["mouse"],
            session=entry["session"],
            split=entry["split"],
            task=entry.get("task", entry["split"]),
            n_units=int(entry["n_units"]),
            sample_ids=z["sample_ids"],
            targets=z["target"] if "target" in z.files else None,
            group_ptr=z["group_ptr"],
            trial_ptr=z["trial_ptr"],
            spike_samples=z["spike_samples"],
            unit_index=z["unit_index"],
            path=path,
        )


def iter_blocks(root: Path, split: str | None = None, task: str | None = None) -> list[BlockData]:
    cat = load_catalog(root)
    out = []
    for entry in cat["blocks"]:
        if split is not None and entry["split"] != split:
            continue
        if task is not None and entry.get("task") != task:
            continue
        out.append(load_block(root, entry))
    return out


def count_matrix(
    block: BlockData,
    *,
    bin_ms: int = 10,
    binary: bool = False,
    average_trials: bool = True,
) -> np.ndarray:
    """Return (n_samples, n_units * n_bins) float32 counts or binary presence.

    Counting uses floor(spike_samples / samples_per_bin), matching the official
    dataloader bin edges. If ``binary``, each (sample, unit, bin) is clipped to 1
    before optional trial averaging (dataloader semantics). If not binary, integer
    event counts are accumulated (count_spikes semantics) then optionally averaged.
    """
    if bin_ms <= 0:
        raise ValueError("bin_ms must be positive")
    samples_per_bin = SAMPLE_RATE_HZ * bin_ms / 1000.0
    if samples_per_bin <= 0 or samples_per_bin % 1:
        raise ValueError("bin_ms must yield a whole number of samples at 30 kHz")
    samples_per_bin_i = int(samples_per_bin)
    n_bins = ceil(WINDOW_SAMPLES / samples_per_bin_i)
    n_feat = block.n_units * n_bins
    n_samples = len(block)

    events_per_sample = np.diff(block.trial_ptr[block.group_ptr])
    sample_indices = np.repeat(np.arange(n_samples), events_per_sample)
    time_bins = (block.spike_samples // samples_per_bin_i).astype(np.intp)
    # clip rare edge bins
    time_bins = np.clip(time_bins, 0, n_bins - 1)
    flat = (sample_indices * block.n_units + block.unit_index) * n_bins + time_bins
    counts = np.bincount(flat, minlength=n_samples * n_feat).astype(np.float32)
    counts = counts.reshape(n_samples, n_feat)
    if binary:
        counts = (counts > 0).astype(np.float32)
    if average_trials:
        n_trials = np.diff(block.group_ptr).astype(np.float32)[:, None]
        counts = counts / np.maximum(n_trials, 1.0)
    return counts


def trial_count_cube(
    block: BlockData,
    sample_index: int,
    *,
    bin_ms: int = 10,
    binary: bool = False,
) -> np.ndarray:
    """Return (n_trials, n_units, n_bins) for one sample."""
    samples_per_bin_i = int(SAMPLE_RATE_HZ * bin_ms / 1000)
    n_bins = ceil(WINDOW_SAMPLES / samples_per_bin_i)
    first, last = block.group_ptr[sample_index : sample_index + 2]
    trials = []
    for t in range(first, last):
        a, b = block.trial_ptr[t : t + 2]
        ss = block.spike_samples[a:b]
        ui = block.unit_index[a:b]
        mat = np.zeros((block.n_units, n_bins), dtype=np.float32)
        if len(ss):
            tb = np.clip(ss // samples_per_bin_i, 0, n_bins - 1)
            flat = ui * n_bins + tb
            c = np.bincount(flat, minlength=block.n_units * n_bins).astype(np.float32)
            mat = c.reshape(block.n_units, n_bins)
            if binary:
                mat = (mat > 0).astype(np.float32)
        trials.append(mat)
    return np.stack(trials, axis=0) if trials else np.zeros((0, block.n_units, n_bins), np.float32)


def apply_vst(x: np.ndarray, transform: TransformName) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if transform == "raw":
        return x
    if transform == "binary":
        return (x > 0).astype(np.float32)
    if transform == "log1p":
        return np.log1p(np.maximum(x, 0.0))
    if transform == "anscombe":
        return (2.0 * np.sqrt(np.maximum(x, 0.0) + 3.0 / 8.0)).astype(np.float32)
    raise ValueError(transform)


def compact_v1_features(
    block: BlockData,
    *,
    transform: TransformName = "anscombe",
    fine_bin_ms: int = 10,
    fine_window_ms: tuple[int, int] = (20, 220),
    coarse_bin_ms: int = 50,
    include_pop_rate: bool = True,
    standardize_block: bool = True,
) -> np.ndarray:
    """Compact float32 features for linear/prototype baselines.

    Default: 10 ms Anscombe over 20–220 ms (20 bins/unit) + 50 ms coarse (5 bins/unit)
    + optional pop-rate. Optionally z-score using **this block's** unlabeled mean/std
    (handles cross-day firing-rate drift for session4 / session5).
    """
    x = multi_resolution_features(
        block,
        transform=transform,
        fine_bin_ms=fine_bin_ms,
        fine_window_ms=fine_window_ms,
        coarse_bin_ms=coarse_bin_ms,
        include_pop_rate=include_pop_rate,
    ).astype(np.float32, copy=False)
    if standardize_block and len(x) > 1:
        mu, sd = standardize_fit(x)
        x = standardize_apply(x, mu, sd)
    return x


def multi_resolution_features(
    block: BlockData,
    *,
    transform: TransformName = "anscombe",
    fine_bin_ms: int = 5,
    fine_window_ms: tuple[int, int] = (0, 250),
    coarse_bin_ms: int = 25,
    include_pop_rate: bool = True,
) -> np.ndarray:
    """Per-sample feature matrix (n_samples, F) with fine+coarse counts + optional pop rate.

    Default: 5 ms × 0–250 ms (50 bins/unit) + 25 ms coarse (10 bins/unit) + pop rate.
    """
    fine = count_matrix(block, bin_ms=fine_bin_ms, binary=(transform == "binary"), average_trials=True)
    coarse = count_matrix(block, bin_ms=coarse_bin_ms, binary=(transform == "binary"), average_trials=True)
    if transform != "binary":
        fine = apply_vst(fine, transform)
        coarse = apply_vst(coarse, transform)

    n_bins_fine = fine.shape[1] // block.n_units
    t0 = max(0, fine_window_ms[0] // fine_bin_ms)
    t1 = min(n_bins_fine, ceil(fine_window_ms[1] / fine_bin_ms))
    fine_u = fine.reshape(len(block), block.n_units, n_bins_fine)[:, :, t0:t1].reshape(len(block), -1)

    parts = [fine_u, coarse]
    if include_pop_rate:
        pop = fine.reshape(len(block), block.n_units, n_bins_fine).mean(axis=(1, 2))
        parts.append(pop.reshape(len(block), 1).astype(np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)


def snr_weights_from_fit(
    X: np.ndarray,
    targets: np.ndarray,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Per-feature SNR across repeated targets on the fit split only (ANOVA-style)."""
    X = np.asarray(X, dtype=np.float64)
    targets = np.asarray(targets)
    classes = np.unique(targets)
    if len(classes) < 2 or len(X) < 4:
        return np.ones(X.shape[1], dtype=np.float32)
    means = []
    within = []
    for c in classes:
        xc = X[targets == c]
        means.append(xc.mean(0))
        if len(xc) > 1:
            within.append(xc.var(0, ddof=1))
    means_arr = np.stack(means, axis=0)
    signal = means_arr.var(axis=0)
    noise = np.mean(np.stack(within, axis=0), axis=0) if within else np.ones_like(signal)
    w = signal / (noise + eps)
    w = w / (np.median(w) + eps)
    return np.clip(w, 0.05, 20.0).astype(np.float32)


def apply_feature_weights(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (np.asarray(X, dtype=np.float32) * np.asarray(w, dtype=np.float32)[None, :]).astype(np.float32)


def huber_pool_vectors(xs: list[np.ndarray], *, z_clip: float = 3.0) -> np.ndarray:
    """Robust mean across trial feature vectors; downweight >z_clip residual bursts."""
    if not xs:
        raise ValueError("empty")
    if len(xs) == 1:
        return np.asarray(xs[0], dtype=np.float32)
    stack = np.stack([np.asarray(x, dtype=np.float64) for x in xs], axis=0)
    med = np.median(stack, axis=0)
    mad = np.median(np.abs(stack - med), axis=0) + 1e-6
    z = np.abs(stack - med) / mad
    weights = np.clip(1.0 - (z / z_clip - 1.0).clip(0, None), 0.05, 1.0)
    # scalar weight per trial = mean over features
    tw = weights.mean(axis=1, keepdims=True)
    return ((stack * tw).sum(0) / tw.sum()).astype(np.float32)


def pool_trials_cube(cube: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Mean, SEM over trials, and noise scale 1/sqrt(T). cube: (T,U,B)."""
    t = max(int(cube.shape[0]), 1)
    mu = cube.mean(axis=0)
    if cube.shape[0] > 1:
        sem = cube.std(axis=0, ddof=1) / np.sqrt(t)
    else:
        sem = np.zeros_like(mu)
    return mu, sem, 1.0 / np.sqrt(t)


def standardize_fit(x: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd = np.where(sd < eps, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def standardize_apply(x: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((x - mu) / sd).astype(np.float32)


def ledoit_wolf_whiten_fit(x: np.ndarray, n_components: int | None = 64):
    """Fit Ledoit-Wolf covariance on centered X; return mean and whitening matrix (F,k)."""
    from sklearn.covariance import LedoitWolf
    from sklearn.decomposition import PCA

    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(axis=0)
    xc = x - mu
    # PCA truncate for stability when F is large
    k = n_components or min(64, xc.shape[1], max(1, xc.shape[0] - 1))
    k = int(min(k, xc.shape[1], max(1, xc.shape[0] - 1)))
    pca = PCA(n_components=k, random_state=0)
    z = pca.fit_transform(xc)
    lw = LedoitWolf().fit(z)
    cov = lw.covariance_
    # Σ^{-1/2} via eigh
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 1e-8, None)
    inv_sqrt = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
    # map original -> whitened PCA space: (x-mu) @ pca.components_.T @ inv_sqrt
    w = pca.components_.T @ inv_sqrt  # (F, k)
    return mu.astype(np.float32), w.astype(np.float32), pca


def coral_align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """CORAL: align source covariance to target (transductive when target=test block)."""
    from sklearn.decomposition import PCA

    # Work in PCA space for stability
    k = min(64, source.shape[1], source.shape[0] - 1, target.shape[0] - 1)
    k = max(1, k)
    pca = PCA(n_components=k, random_state=0).fit(np.vstack([source, target]))
    xs = pca.transform(source)
    xt = pca.transform(target)

    def _cov(a):
        a = a - a.mean(0, keepdims=True)
        return (a.T @ a) / max(len(a) - 1, 1) + 1e-6 * np.eye(a.shape[1])

    cs, ct = _cov(xs), _cov(xt)
    es, vs = np.linalg.eigh(cs)
    et, vt = np.linalg.eigh(ct)
    cs_inv_sqrt = vs @ np.diag(1.0 / np.sqrt(np.clip(es, 1e-8, None))) @ vs.T
    ct_sqrt = vt @ np.diag(np.sqrt(np.clip(et, 1e-8, None))) @ vt.T
    a = cs_inv_sqrt @ ct_sqrt
    xs_aligned = xs @ a
    # map back approximately via pca inverse
    return pca.inverse_transform(xs_aligned).astype(np.float32)


def raised_cosine_basis(n_bins: int, n_basis: int = 8) -> np.ndarray:
    """(n_bins, n_basis) raised-cosine temporal basis on [0,1]."""
    t = np.linspace(0, 1, n_bins, dtype=np.float64)
    centers = np.linspace(0, 1, n_basis)
    width = 1.5 / max(n_basis - 1, 1)
    B = []
    for c in centers:
        x = (t - c) / width
        B.append(np.where(np.abs(x) <= 1.0, 0.5 * (np.cos(np.pi * x) + 1.0), 0.0))
    return np.stack(B, axis=1).astype(np.float32)
