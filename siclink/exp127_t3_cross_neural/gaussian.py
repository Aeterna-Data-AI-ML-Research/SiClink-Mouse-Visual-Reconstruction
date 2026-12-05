"""Bessel-corrected within-glyph residuals, Ledoit-Wolf Σ⁻¹, per-channel EB, Gaussian LL."""
from __future__ import annotations

import numpy as np


def bessel_residuals(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Y (G,R,D) train repeats → residuals e with factor sqrt(R/(R-1)), and Emp mean (G,D).
    """
    Y = np.asarray(Y, np.float64)
    G, R, D = Y.shape
    assert R >= 2
    emp = Y.mean(1)
    e = (Y - emp[:, None, :]) * np.sqrt(R / (R - 1.0))
    return e.reshape(-1, D), emp


def ledoit_wolf_cov(X: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Ledoit-Wolf covariance with assume_centered=True (no mean subtraction).
    X (n,p). Returns (Sigma, shrinkage_alpha).
    """
    X = np.asarray(X, np.float64)
    n, p = X.shape
    assert n >= 2 and p >= 1
    # sample covariance (centered assumed)
    emp_cov = (X.T @ X) / n
    mu = float(np.trace(emp_cov)) / p
    # β̂², δ̂² from LW 2004 / sklearn
    X2 = X ** 2
    # sum_i ||x_i x_i^T - S||_F^2 / n^2  ≈ beta_hat
    # Efficient: sum_i (||x_i||^2)^2 - 2*sum_i x_i^T S x_i + n||S||_F^2
    # sklearn: beta_ = np.sum(emp_cov_ ** 2) path via:
    delta_hat = float(np.sum((emp_cov - mu * np.eye(p)) ** 2))
    # sum over samples of ||x x^T - S||^2
    sum_x2 = np.sum(X2, axis=1)  # (n,)
    # ||x_i x_i^T||_F^2 = (||x_i||^2)^2
    term1 = float(np.sum(sum_x2 ** 2))
    # 2 x_i^T S x_i = 2 sum_{jk} x_{ij} S_{jk} x_{ik}
    Sx = X @ emp_cov  # (n,p)
    term2 = float(2.0 * np.sum(X * Sx))
    term3 = float(n * np.sum(emp_cov ** 2))
    beta_hat = (term1 - term2 + term3) / n
    # beta_hat should be >= delta? clamp
    beta_hat = min(beta_hat, delta_hat)
    alpha = 0.0 if delta_hat < 1e-18 else float(beta_hat / delta_hat / n)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    Sigma = (1.0 - alpha) * emp_cov + alpha * mu * np.eye(p)
    return Sigma, alpha


def fit_sigma_inv(Y_train_reps: np.ndarray) -> dict:
    """LedoitWolf on Bessel residuals; return Sigma_inv, alpha_LW, min_eig."""
    e, emp = bessel_residuals(Y_train_reps)
    Sigma, alpha = ledoit_wolf_cov(e)
    evals = np.linalg.eigvalsh(Sigma)
    assert float(evals.min()) > 0.0, float(evals.min())
    Sigma_inv = np.linalg.inv(Sigma)
    return dict(Sigma=Sigma, Sigma_inv=Sigma_inv, alpha_LW=float(alpha), min_eig=float(evals.min()), emp=emp)


def channel_noise_var(Y: np.ndarray) -> np.ndarray:
    """Per-channel single-trial noise σ²_j from Bessel residuals (mean over glyphs)."""
    e, _ = bessel_residuals(Y)  # (G*R, D)
    return e.var(0, ddof=1)


def eb_shrink(
    emp: np.ndarray,
    prior: np.ndarray,
    sigma2: np.ndarray,
    R: int,
    kappa: float,
) -> np.ndarray:
    """
    Per-channel EB: w_j = (R τ_j²) / (R τ_j² + κ σ_j²),
    τ_j² = clip(mean((emp-prior)²) − σ_j²/R, 1e-4, None).
    emp, prior (G,D); sigma2 (D,).
    """
    emp = np.asarray(emp, np.float64)
    prior = np.asarray(prior, np.float64)
    sigma2 = np.asarray(sigma2, np.float64)
    resid2 = ((emp - prior) ** 2).mean(0)
    tau2 = np.clip(resid2 - sigma2 / max(R, 1), 1e-4, None)
    w = (R * tau2) / (R * tau2 + float(kappa) * sigma2 + 1e-12)
    return w[None, :] * emp + (1.0 - w[None, :]) * prior


def gaussian_ll(Q: np.ndarray, Mu: np.ndarray, Sigma_inv: np.ndarray) -> np.ndarray:
    """
    L[i,g] = q_iᵀ Σ⁻¹ μ_g − 0.5 μ_gᵀ Σ⁻¹ μ_g.
    Q (N,D), Mu (G,D) → (N,G).
    """
    Q = np.asarray(Q, np.float64)
    Mu = np.asarray(Mu, np.float64)
    Sinv = np.asarray(Sigma_inv, np.float64)
    Smu = Mu @ Sinv
    quad = 0.5 * (Mu * Smu).sum(1)  # (G,)
    return Q @ Smu.T - quad[None, :]
