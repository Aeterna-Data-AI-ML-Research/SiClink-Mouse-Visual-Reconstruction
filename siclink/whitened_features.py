"""Multi-resolution Anscombe features + rank-gauss / block-z + Ledoit-Wolf whitening."""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

from .features import BlockData, apply_vst, count_matrix, multi_resolution_features, standardize_apply, standardize_fit
from .paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def multiscale_v2_features(block: BlockData) -> np.ndarray:
    """Fine 10ms@20-220 + coarse 40ms@0-240 + total rate + burst max (per sample)."""
    fine = count_matrix(block, bin_ms=10, binary=False, average_trials=True)
    coarse = count_matrix(block, bin_ms=40, binary=False, average_trials=True)
    fine = apply_vst(fine, "anscombe")
    coarse = apply_vst(coarse, "anscombe")
    n_bins_f = fine.shape[1] // block.n_units
    # 20..220 ms → bins 2..22 at 10ms
    t0, t1 = 2, 22
    fine_u = fine.reshape(len(block), block.n_units, n_bins_f)[:, :, t0:t1]
    n_bins_c = coarse.shape[1] // block.n_units
    coarse_u = coarse.reshape(len(block), block.n_units, n_bins_c)[:, :, :6]  # 0..240
    rate = fine_u.mean(axis=(1, 2), keepdims=False)
    burst = fine_u.max(axis=2).mean(axis=1)
    parts = [
        fine_u.reshape(len(block), -1),
        coarse_u.reshape(len(block), -1),
        rate.reshape(-1, 1),
        burst.reshape(-1, 1),
    ]
    return np.concatenate(parts, axis=1).astype(np.float32)


def rank_gauss_block(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-feature rank → inverse-normal (session block marginal → N(0,1))."""
    from scipy.stats import norm

    x = np.asarray(x, dtype=np.float64)
    n, f = x.shape
    out = np.empty_like(x, dtype=np.float64)
    # ranks average ties
    for j in range(f):
        col = x[:, j]
        order = col.argsort(kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        # tie mid-ranks
        # simple: use average via scipy? keep fast unique
        u, inv, counts = np.unique(col, return_inverse=True, return_counts=True)
        # mid-rank per unique value
        mid = np.zeros(len(u), dtype=np.float64)
        # compute mid ranks from sorted
        sorted_vals = col[order]
        i = 0
        while i < n:
            j2 = i
            while j2 + 1 < n and sorted_vals[j2 + 1] == sorted_vals[i]:
                j2 += 1
            mid_rank = 0.5 * ((i + 1) + (j2 + 1))
            ranks[order[i : j2 + 1]] = mid_rank
            i = j2 + 1
        # map to (0,1) then ppf
        p = (ranks - 0.5) / n
        p = np.clip(p, eps, 1.0 - eps)
        out[:, j] = norm.ppf(p)
    return out.astype(np.float32)


def block_normalize(x: np.ndarray, mode: str = "zscore") -> np.ndarray:
    if mode == "zscore":
        mu, sd = standardize_fit(x)
        return standardize_apply(x, mu, sd)
    if mode == "rankgauss":
        return rank_gauss_block(x)
    raise ValueError(mode)


def fit_whitened_centroids(X: np.ndarray, y: np.ndarray, *, pca_dim: int = 256):
    """PCA → Ledoit-Wolf within-class residual whitening → class centroids."""
    classes = np.unique(y)
    d = int(min(pca_dim, X.shape[0] - 1, X.shape[1]))
    pca = PCA(n_components=d, random_state=0)
    Z = pca.fit_transform(X).astype(np.float32)
    resid = []
    for c in classes:
        zc = Z[y == c]
        resid.append(zc - zc.mean(0, keepdims=True))
    R = np.concatenate(resid, 0)
    if len(R) < 4:
        W = np.eye(d, dtype=np.float32)
    else:
        lw = LedoitWolf().fit(R.astype(np.float64))
        evals, evecs = np.linalg.eigh(lw.covariance_)
        evals = np.clip(evals, 1e-6, None)
        W = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
        W = W.astype(np.float32)
    Zw = (Z @ W).astype(np.float32)
    C = np.stack([Zw[y == c].mean(0) for c in classes]).astype(np.float32)
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-8)
    return {
        "pca": pca,
        "W": W,
        "classes": classes.astype(np.int64),
        "centroids_n": Cn,
        "dim": d,
    }


def embed_whitened(state, X: np.ndarray) -> np.ndarray:
    Z = state["pca"].transform(X).astype(np.float32)
    Zw = (Z @ state["W"]).astype(np.float32)
    return Zw / (np.linalg.norm(Zw, axis=1, keepdims=True) + 1e-8)


def contour_pca_targets(bin_pics_u8: np.ndarray, *, d: int = 384, device=None) -> np.ndarray:
    """L2-normalized multi-scale oriented-contour PCA-d features for all glyphs."""
    import torch

    from .ocf_approx import contour_energy_maps
    from .losses import OrientedContourBank

    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    g01 = (bin_pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    x = torch.from_numpy(g01).to(device)
    bank = OrientedContourBank().to(device)
    energy = contour_energy_maps(x, bank=bank, pool=4).cpu().numpy().astype(np.float32)
    # PCA
    mu = energy.mean(0, keepdims=True)
    xc = energy - mu
    k = min(d, xc.shape[0] - 1, xc.shape[1])
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    basis = vt[:k].astype(np.float32)
    z = (xc @ basis.T).astype(np.float32)
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
    return z, {"mu": mu.astype(np.float32), "basis": basis}
