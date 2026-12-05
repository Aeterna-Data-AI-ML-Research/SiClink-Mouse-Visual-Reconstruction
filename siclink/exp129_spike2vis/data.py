"""23-bin Anscombe cubes + rich_features PCA-128 for EXP129."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from siclink.exp28_krr_assign.features import glyph_features

SAMPLE_RATE = 30_000
BIN_MS = 10
SAMPLES_PER_BIN = SAMPLE_RATE * BIN_MS // 1000  # 300
# bins covering [20, 250) ms → indices 2..24 inclusive (23 bins) within 0..24 (250ms window)
BIN0 = 2
N_BINS = 23


def rich_features(bank01: np.ndarray) -> np.ndarray:
    bank = np.asarray(bank01, np.float32)
    coarse = gaussian_filter(bank, (0, 4, 4))[:, 4::8, 4::8].reshape(len(bank), -1)
    out = [glyph_features(bank), coarse]
    xx, xy, yy = [gaussian_filter(bank, (0, 4, 4), order=o) for o in ((0, 2, 0), (0, 1, 1), (0, 0, 2))]
    for a in np.arange(4) * np.pi / 4:
        c, s = np.cos(a), np.sin(a)
        v = c * c * xx + 2 * s * c * xy + s * s * yy
        out.append(gaussian_filter(v * v, (0, 6, 6))[:, 4::8, 4::8].reshape(len(bank), -1))
    return np.concatenate(out, axis=1).astype(np.float64)


def fit_pca128(F: np.ndarray) -> dict:
    """Standardize + PCA-128 via SVD. F (G,D) seen only."""
    mu = F.mean(0)
    sd = np.maximum(F.std(0), 1e-6)
    Xs = (F - mu) / sd
    # economy SVD
    _, s, vt = np.linalg.svd(Xs, full_matrices=False)
    comps = vt[:128].T  # (D,128)
    evr = (s[:128] ** 2) / max(float((s ** 2).sum()), 1e-12)
    return dict(mu=mu, sd=sd, components=comps, explained_variance_ratio=evr)


def transform_pca(F: np.ndarray, pca: dict) -> np.ndarray:
    Xs = (F - pca["mu"]) / pca["sd"]
    return Xs @ pca["components"]


def anscombe(x: np.ndarray) -> np.ndarray:
    return 2.0 * np.sqrt(np.asarray(x, np.float64) + 3.0 / 8.0)


def load_session_cube(npz_path, glyph_ids: np.ndarray, n_units: int) -> np.ndarray:
    """Return (G, 4, U, 23) raw counts for glyphs in glyph_ids order."""
    z = np.load(npz_path)
    target = np.asarray(z["target"], np.int64)
    gp = z["group_ptr"]
    tp = z["trial_ptr"]
    ss = z["spike_samples"]
    ui = z["unit_index"]
    G = len(glyph_ids)
    out = np.zeros((G, 4, n_units, N_BINS), np.float32)
    # map glyph → list of sample indices (expect 4)
    from collections import defaultdict

    buckets: dict[int, list[int]] = defaultdict(list)
    for i, g in enumerate(target.tolist()):
        buckets[int(g)].append(i)
    for gi, g in enumerate(glyph_ids.tolist()):
        ix = sorted(buckets[int(g)])
        assert len(ix) >= 4, (g, len(ix))
        for r, si in enumerate(ix[:4]):
            # one trial per sample
            t0, t1 = int(gp[si]), int(gp[si + 1])
            assert t1 - t0 == 1
            a, b = int(tp[t0]), int(tp[t0 + 1])
            if b <= a:
                continue
            sm = ss[a:b]
            un = ui[a:b]
            bins = (sm // SAMPLES_PER_BIN).astype(np.int64)
            msk = (bins >= BIN0) & (bins < BIN0 + N_BINS)
            if not np.any(msk):
                continue
            bb = bins[msk] - BIN0
            uu = un[msk]
            # keep units in range
            ok = (uu >= 0) & (uu < n_units)
            bb, uu = bb[ok], uu[ok]
            np.add.at(out[gi, r], (uu, bb), 1)
    return out


def load_session_cube_unlabeled(npz_path, glyph_ids: np.ndarray, n_units: int) -> np.ndarray:
    """Test blocks without target: assume rows 0..2747 order × 4 repeats contiguous."""
    z = np.load(npz_path)
    gp = z["group_ptr"]
    tp = z["trial_ptr"]
    ss = z["spike_samples"]
    ui = z["unit_index"]
    n_s = len(z["sample_ids"])
    # Task2/3: 2748 glyphs × 4 repeats = 10992, or task3 R=1: 2748
    if n_s == 2748:
        n_rep = 1
    elif n_s == 10992:
        n_rep = 4
    else:
        raise RuntimeError(f"unexpected n_samples={n_s} in {npz_path}")
    full = np.zeros((2748, n_rep, n_units, N_BINS), np.float32)
    for si in range(n_s):
        g = si // n_rep
        r = si % n_rep
        t0, t1 = int(gp[si]), int(gp[si + 1])
        for t in range(t0, t1):
            a, b = int(tp[t]), int(tp[t + 1])
            if b <= a:
                continue
            sm, un = ss[a:b], ui[a:b]
            bins = (sm // SAMPLES_PER_BIN).astype(np.int64)
            msk = (bins >= BIN0) & (bins < BIN0 + N_BINS)
            if not np.any(msk):
                continue
            bb = bins[msk] - BIN0
            uu = un[msk]
            ok = (uu >= 0) & (uu < n_units)
            np.add.at(full[g, r], (uu[ok], bb[ok]), 1)
    return full[np.asarray(glyph_ids, np.int64)]


def standardize_cube(cube: np.ndarray, fit_reps: list[int] | None) -> tuple[np.ndarray, dict]:
    """
    cube (G,R,U,23) → Anscombe then z-score per (unit,bin).
    If fit_reps given, use those reps only for mean/std; else all reps.
    """
    A = anscombe(cube)
    if fit_reps is None:
        mu = A.mean((0, 1))
        sd = np.maximum(A.std((0, 1)), 1e-3)
    else:
        mu = A[:, fit_reps].mean((0, 1))
        sd = np.maximum(A[:, fit_reps].std((0, 1)), 1e-3)
    Z = ((A - mu) / sd).astype(np.float32)
    return Z, dict(mu=mu, sd=sd)
