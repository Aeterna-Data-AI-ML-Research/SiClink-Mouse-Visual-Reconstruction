"""Glyph features, RBF kernel, KRR, Poisson LL, Hungarian assign — notebook-faithful."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

WINDOWS = [(4, 6), (6, 8), (8, 10), (10, 13), (13, 17), (17, 25)]  # 10 ms bins → 40–250 ms
LAM_DEFAULT = 1.0
RELIABILITY_POWER = 0.75


def glyph_features(I: np.ndarray) -> np.ndarray:
    """Blurred ink + oriented second-derivative energy (σ∈{1,2}), notebook-identical."""
    fs = [gaussian_filter(I, (0, 2, 2))[:, 2::4, 2::4].reshape(len(I), -1)]
    for s in (1, 2):
        gxx = gaussian_filter(I, (0, s, s), order=(0, 0, 2))
        gyy = gaussian_filter(I, (0, s, s), order=(0, 2, 0))
        gxy = gaussian_filter(I, (0, s, s), order=(0, 1, 1))
        for th in np.arange(4) * np.pi / 4:
            d = np.cos(th) ** 2 * gxx + np.sin(th) ** 2 * gyy + 2 * np.sin(th) * np.cos(th) * gxy
            fs.append(gaussian_filter(d**2, (0, 3, 3))[:, 4::8, 4::8].reshape(len(I), -1))
    return np.concatenate(fs, 1)


def sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A**2).sum(1)[:, None] + (B**2).sum(1)[None] - 2 * A @ B.T


def build_kernels(
    GT: np.ndarray,
    CG: np.ndarray,
    *,
    lam: float = LAM_DEFAULT,
) -> dict:
    Ftr, Fc = glyph_features(GT), glyph_features(CG)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr, Fc = (Ftr - mu) / sd, (Fc - mu) / sd
    D2 = sqdist(Ftr, Ftr)
    gamma = 1 / (4 * np.median(D2))
    K_tt = np.exp(-gamma * D2)
    K_ct = np.exp(-gamma * sqdist(Fc, Ftr))
    K_inv = np.linalg.inv(K_tt + lam * np.eye(len(K_tt)))
    half = np.random.default_rng(1).permutation(len(GT))
    return {
        "Ftr": Ftr,
        "Fc": Fc,
        "gamma": float(gamma),
        "K_tt": K_tt.astype(np.float64),
        "K_ct": K_ct.astype(np.float64),
        "K_inv": K_inv.astype(np.float64),
        "lam": float(lam),
        "HA": half[: len(GT) // 2],
        "HB": half[len(GT) // 2 :],
    }


def krr(Y: np.ndarray, kern: dict) -> tuple[np.ndarray, np.ndarray]:
    """Fit on 2,748 training glyphs → rates for train glyphs and Task-1 candidates."""
    K_inv, K_tt, K_ct = kern["K_inv"], kern["K_tt"], kern["K_ct"]
    m = Y.mean(0)
    a = K_inv @ (Y - m)
    return np.maximum(K_tt @ a + m, 0.01), np.maximum(K_ct @ a + m, 0.01)


def krr_half(Y: np.ndarray, idx_fit: np.ndarray, kern: dict) -> np.ndarray:
    K_tt, lam = kern["K_tt"], kern["lam"]
    m = Y[idx_fit].mean(0)
    a = np.linalg.solve(
        K_tt[np.ix_(idx_fit, idx_fit)] + lam * np.eye(len(idx_fit)),
        Y[idx_fit] - m,
    )
    return K_tt[:, idx_fit] @ a + m


def reliability(Y_mean: np.ndarray, single: np.ndarray, kern: dict, power: float = RELIABILITY_POWER) -> np.ndarray:
    HA, HB = kern["HA"], kern["HB"]
    p = krr_half(Y_mean, HA, kern)[HB]
    o = single[HB]
    r = np.array(
        [
            np.corrcoef(p[:, j], o[:, j])[0, 1] if o[:, j].std() > 0 and p[:, j].std() > 0 else 0.0
            for j in range(o.shape[1])
        ]
    )
    r = np.nan_to_num(np.maximum(r, 0)) ** power
    return r / r.mean()


def poisson_ll(counts: np.ndarray, n: float, rate: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    rate = np.maximum(rate, 0.01)
    w = np.ones(rate.shape[1], dtype=np.float64) if w is None else w
    return (counts * w) @ np.log(rate).T - n * (rate * w).sum(1)[None]


def arousal_gains(
    counts: np.ndarray,
    rate: np.ndarray,
    w: np.ndarray | None = None,
    *,
    n: float = 1.0,
    clip: tuple[float, float] = (0.5, 2.0),
) -> np.ndarray:
    """Closed-form per-observation multiplicative arousal gain.

    ``ĝ_i = Σ_j w_j c_ij / (n Σ_j w_j μ_j)`` with ``μ`` = mean candidate rate,
    clipped to ``clip``. ``n`` is the trial count so 4-trial summed counts are
    compared to per-trial rates (CP2 fix).
    """
    rate = np.maximum(rate, 0.01)
    w = np.ones(rate.shape[1], dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    mu = rate.mean(0)
    num = (np.asarray(counts, dtype=np.float64) * w).sum(1)
    den = float(max(n, 1e-6) * (mu * w).sum())
    return np.clip(num / max(den, 1e-6), clip[0], clip[1]).astype(np.float64)


def poisson_ll_arousal(
    counts: np.ndarray,
    n: float,
    rate: np.ndarray,
    w: np.ndarray | None = None,
    *,
    clip: tuple[float, float] = (0.5, 2.0),
    gains: np.ndarray | None = None,
) -> np.ndarray:
    """Fano-scaled Poisson LL with per-trial multiplicative arousal gain.

    ``L_ij = Σ_u w_u [ c_iu log(g_i r_ju) − n g_i r_ju ]``.
    """
    rate = np.maximum(rate, 0.01)
    w = np.ones(rate.shape[1], dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    g = arousal_gains(counts, rate, w, n=n, clip=clip) if gains is None else np.asarray(gains, dtype=np.float64)
    cw = (np.asarray(counts, dtype=np.float64) * w).sum(1)  # (n_obs,)
    return (counts * w) @ np.log(rate).T + np.log(g)[:, None] * cw[:, None] - n * g[:, None] * (rate * w).sum(1)[None]


def assign(L: np.ndarray) -> np.ndarray:
    r, c = linear_sum_assignment(-L)
    a = np.empty(len(L), dtype=np.int64)
    a[r] = c
    return a
