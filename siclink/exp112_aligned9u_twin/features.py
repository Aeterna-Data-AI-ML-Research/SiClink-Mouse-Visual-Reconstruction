"""Latency-aligned 9*U (6*U Anscombe + 3*U GEVP) + source reliability weights."""
from __future__ import annotations

import numpy as np

from scripts.exp50_temporal_filters import project, time_bank, time_components


def _corr_cols(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Column-wise Pearson corr; a,b (N,D)."""
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12
    return np.nan_to_num((a * b).sum(0) / den, nan=0.0)


def fit_profile(raw_sessions: list[np.ndarray], reps: list[int]) -> np.ndarray:
    parts = [raw[:, reps].reshape(-1, *raw.shape[-2:]) for raw in raw_sessions]
    return np.concatenate(parts, 0).mean(0)


def raw_Y9_unscaled(raw: np.ndarray, profile: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """raw (G,R,U,25) → Y9 (G,R,U,9) unstandardized."""
    G, R, U, _ = raw.shape
    regular, smooth = time_bank(raw, profile)
    ans = 2.0 * np.sqrt(np.maximum(regular, 0.0) + 0.375)  # G,R,6U
    ans = ans.reshape(G, R, U, 6)
    smooth4 = smooth.reshape(G, R, U, 8)
    gev = project(smooth4, filt).reshape(G, R, U, 3)
    return np.concatenate([ans, gev], axis=-1).astype(np.float32)


def standardize_flat(
    flat: np.ndarray,
    *,
    mu: np.ndarray | None = None,
    sd: np.ndarray | None = None,
    noise_correct: bool = False,
    fit_R: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """flat (G,R,D) → standardized, mu, sd."""
    G, R, D = flat.shape
    if mu is None or sd is None:
        if noise_correct:
            data = flat.mean(1)
            mu = flat.mean((0, 1))
            observed_var = data.var(0)
            noise = flat.var(1, ddof=1).mean(0) if R > 1 else np.zeros(D)
            sd = np.sqrt(np.maximum(observed_var + noise * (1.0 / fit_R - 1.0 / R), 0.08**2))
            sd = np.maximum(sd, 1e-4)
        else:
            mu = flat.mean((0, 1))
            sd = np.maximum(flat.std((0, 1)), 1e-4)
    return ((flat - mu) / sd).astype(np.float32), mu.astype(np.float64), sd.astype(np.float64)


def build_bank_Y9(
    raw_all4: list[np.ndarray],
    fit_sessions: list[int],
    fit_reps: list[int],
) -> dict:
    """
    Build per-session Y9 for one mouse.
    profile / filt / mu / sd / sqrt_w fit STRICTLY on fit sessions×reps.
    """
    fit_raws = [raw_all4[s] for s in fit_sessions]
    profile = fit_profile(fit_raws, fit_reps)
    days = []
    for s in fit_sessions:
        _, smooth = time_bank(raw_all4[s][:, fit_reps], profile)
        G = raw_all4[s].shape[0]
        Rf = len(fit_reps)
        U = raw_all4[s].shape[2]
        days.append(smooth.reshape(G, Rf, U, 8))
    filt = time_components(days, task="t3")
    U = raw_all4[0].shape[2]

    # Unscaled fit cells → joint mu/sd
    fit_cells = []
    for s in fit_sessions:
        Y = raw_Y9_unscaled(raw_all4[s][:, fit_reps], profile, filt)  # G,Rf,U,9
        fit_cells.append(Y)
    fit_cat = np.concatenate(fit_cells, 1)  # G, n_fit, U, 9
    flat_fit = fit_cat.reshape(fit_cat.shape[0], fit_cat.shape[1], U * 9)
    mu = flat_fit.mean((0, 1))
    sd = np.maximum(flat_fit.std((0, 1)), 1e-4)

    Y9_sess = []
    for s in range(4):
        Yu = raw_Y9_unscaled(raw_all4[s], profile, filt)
        flat = Yu.reshape(Yu.shape[0], Yu.shape[1], U * 9)
        if s in fit_sessions:
            Yn, _, _ = standardize_flat(flat, mu=mu, sd=sd)
        else:
            Yn, _, _ = standardize_flat(flat, noise_correct=True, fit_R=len(fit_reps))
        Y9_sess.append(Yn.reshape(Yu.shape[0], Yu.shape[1], U, 9))

    # Source split-half reliability on fit_cat (already unscaled — use standardized fit)
    fit_std = ((flat_fit - mu) / sd).astype(np.float32)
    Rt = fit_std.shape[1]
    half = max(1, Rt // 2)
    a = fit_std[:, :half].mean(1)
    b = fit_std[:, half:].mean(1)
    r_tr = np.clip(_corr_cols(a, b), 0.0, 1.0)
    sqrt_w = np.clip(r_tr, 0.01, 1.0) ** 0.375

    return dict(
        Y9_sess=Y9_sess,
        filt=filt,
        profile=profile,
        mu=mu,
        sd=sd,
        sqrt_w=sqrt_w.astype(np.float64),
        r_tr=r_tr.astype(np.float64),
        U=U,
        D=U * 9,
    )


def apply_sqrt_w_flat(Y_flat: np.ndarray, sqrt_w: np.ndarray) -> np.ndarray:
    return Y_flat * sqrt_w.reshape(1, *([1] * (Y_flat.ndim - 2)), -1)


def s4_dead_sqrt_w(Y9_s4: np.ndarray, power_sqrt: float = 0.125) -> np.ndarray:
    """TRANSDUCTIVE unlabeled dead_p0.25 → (U*9,) sqrt weights."""
    G, R, U, F = Y9_s4.shape
    assert F == 9 and R >= 4
    a = Y9_s4[:, :2].mean(1)
    b = Y9_s4[:, 2:4].mean(1)
    r_u = np.zeros(U)
    for u in range(U):
        rs = []
        for f in range(9):
            x, y = a[:, u, f], b[:, u, f]
            if x.std() < 1e-8 or y.std() < 1e-8:
                rs.append(0.0)
            else:
                rs.append(float(np.corrcoef(x, y)[0, 1]))
        r_u[u] = float(np.nan_to_num(np.mean(rs), nan=0.0))
    r_u = np.clip(r_u, 0.0, 1.0)
    w_u = np.clip(r_u, 0.01, 1.0) ** power_sqrt
    return np.repeat(w_u, 9).astype(np.float64)
