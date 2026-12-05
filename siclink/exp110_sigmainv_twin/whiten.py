"""Within-glyph single-trial Σ_tr and whitening W = Σ^{-1/2}."""
from __future__ import annotations

import numpy as np


def build_sigma_whiten(Y_trials_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Y_trials_fit: (G_fit, n_trials, D) — fit glyphs only.
    Returns Σ_tr (D,D), W_whiten = Σ^{-1/2}.
    """
    assert Y_trials_fit.ndim == 3
    G, R, D = Y_trials_fit.shape
    m = Y_trials_fit.mean(1)
    e = (Y_trials_fit - m[:, None]).reshape(-1, D)
    cov = (e.T @ e) / (G * (R - 1))
    diag = np.diag(cov).copy()
    reg = max(0.025, 0.2 * float(np.median(diag)))
    Sigma = 0.55 * cov + 0.45 * np.diag(diag) + reg * np.eye(D)
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.maximum(evals, 1e-6)
    W = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
    return Sigma.astype(np.float64), W.astype(np.float64)
