"""Exact Primal Sherman-Morrison Leave-One-Query-Out Gaussian LL."""
from __future__ import annotations

import numpy as np


def row_zscore(L: np.ndarray) -> np.ndarray:
    L = np.asarray(L, np.float64)
    m = L.mean(1, keepdims=True)
    s = L.std(1, keepdims=True) + 1e-6
    return ((L - m) / s).astype(np.float64)


def loo_gaussian_ll(
    Z: np.ndarray,
    U: np.ndarray,
    Y: np.ndarray,
    w: np.ndarray,
    lam: float,
    alpha_amp: float,
    Prec: np.ndarray,
) -> np.ndarray:
    """
    Exact primal Sherman-Morrison LOO Gaussian LL.

    Z,U (N,D_lat), Y (N,D_y), w (N,), Prec (D_y,D_y) SPD.
    Returns L (N,N) with L[i,g] = LOO score of query i vs gallery template g.
    """
    Z = np.asarray(Z, np.float64)
    U = np.asarray(U, np.float64)
    Y = np.asarray(Y, np.float64)
    w = np.asarray(w, np.float64).ravel()
    Prec = np.asarray(Prec, np.float64)
    N, D = Z.shape
    assert U.shape == (N, D)
    assert Y.shape[0] == N
    assert w.shape == (N,)
    assert Prec.shape[0] == Y.shape[1]

    A = (Z.T * w) @ Z + float(lam) * np.eye(D)
    A_inv = np.linalg.inv(A)
    W = A_inv @ ((Z.T * w) @ Y)
    R = Y - Z @ W
    AZ = Z @ A_inv
    h = w * np.sum(Z * AZ, axis=1)
    assert float(h.max()) < 0.99, float(h.max())
    V = AZ * (w / (1.0 - h))[:, None]
    M = float(alpha_amp) * (U @ W)
    C = float(alpha_amp) * (V @ U.T)
    PY = Y @ Prec
    PR = R @ Prec
    S = PY @ M.T
    b = np.sum(M * (M @ Prec), axis=1)[None, :]
    d = np.sum(PY * R, axis=1, keepdims=True)
    e = np.sum(PR * R, axis=1, keepdims=True)
    F = PR @ M.T
    L_loo = (S - C * d) - 0.5 * (b - 2.0 * C * F + (C ** 2) * e)
    return L_loo.astype(np.float64)


def align_loop(
    Y: np.ndarray,
    U: np.ndarray,
    Prec: np.ndarray,
    L_init: np.ndarray,
    *,
    lam: float,
    alpha_amp: float,
    tau_z: float,
    top_q_pct: float,
    n_iters: int,
    posterior_fn,
) -> list[np.ndarray]:
    """
    Confidence-filtered hard-anchor alignment iterations.
    Returns list of L matrices: [L_init, L_1, ..., L_n_iters].
    """
    from scripts.exp32_expected_ocf import posterior as _post

    post = posterior_fn or _post
    Ls = [np.asarray(L_init, np.float64)]
    L = Ls[0]
    N = len(Y)
    for _ in range(int(n_iters)):
        Lz = row_zscore(L)
        P = post(Lz.astype(np.float32), float(tau_z))
        conf = P.max(1)
        top1 = P.argmax(1)
        Z = U[top1]
        thr = np.quantile(conf, 1.0 - float(top_q_pct) / 100.0)
        w = (conf >= thr - 1e-15).astype(np.float64)
        # ensure at least 1 anchor
        if w.sum() < 1:
            w[int(np.argmax(conf))] = 1.0
        L = loo_gaussian_ll(Z, U, Y, w, lam, alpha_amp, Prec)
        Ls.append(L)
    return Ls
