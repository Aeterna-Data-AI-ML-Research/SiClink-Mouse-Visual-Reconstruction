"""Leak-free Empirical-Bayes same-session shrinkage: 0 yt in formula."""
from __future__ import annotations

import numpy as np


def alpha_from_var(sig_drift2: float, sig_noise2: float, R_in: int) -> float:
    """α(R) = σ_drift² / (σ_drift² + σ_noise² / R) — no labels involved."""
    return float(sig_drift2 / (sig_drift2 + sig_noise2 / max(R_in, 1)))


def shrink_prototype(proto: np.ndarray, session_mean: np.ndarray, alpha: float) -> np.ndarray:
    """ŷ = α·proto + (1-α)·session_mean — uses only features, never yt."""
    return alpha * proto + (1.0 - alpha) * session_mean


def test_alpha_increases_with_R():
    a3 = alpha_from_var(1.0, 4.0, 3)
    a4 = alpha_from_var(1.0, 4.0, 4)
    assert a4 > a3


def test_shrink_has_no_yt_argument():
    import inspect

    sig = inspect.signature(shrink_prototype)
    assert "yt" not in sig.parameters
    assert "y" not in sig.parameters
    assert "label" not in sig.parameters


def test_shrink_numeric():
    proto = np.ones(5)
    mean = np.zeros(5)
    out = shrink_prototype(proto, mean, 0.5)
    assert np.allclose(out, 0.5)
