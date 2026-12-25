"""CrossMouse encoder and calibrated scorer from the public SiClink v10 bundle.

Source: Kaggle dataset shipeixing/siclink-v10-lb63-03739-open-solution (AlexBingo), code licensed Apache-2.0.
Functions are copied unchanged except that CUDA-only device checks also accept Apple MPS and training reports its loss.
"""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from v10_blocks import DifferentiableGaborDoG, SEBlock2D, SEResBlock2D, sinkhorn_log, warp_raw_bicubic


# --- from siclink_core.py
class CalibratedWhitenedScorer:
    """Error-aware calibrated Gaussian likelihood in generalized whitening eigenbasis.

    Follows exact Bayesian generative likelihood:
      y | c ~ N(a + b * mu_c, V / n + kappa * H)
    in the eigenbasis that simultaneously diagonalizes shrinkage trial-noise covariance
    Sigma_a = (1 - alpha) * S + alpha * diag(S) and template signal covariance!
    """

    def __init__(self, alpha: float = 0.30, eps: float = 1e-4):
        self.alpha = alpha
        self.eps = eps
        self.W = None  # whitening+rotation matrix (D, K)
        self.a = None
        self.b = None
        self.H = None
        self.V_base = None

    def fit_basis(self, residuals: np.ndarray, templates: np.ndarray):
        """Fit whitening matrix from noise residuals (N_res, D) and template signal (M, D)."""
        D = residuals.shape[1]
        S = (residuals.T.astype(np.float64) @ residuals.astype(np.float64)) / max(len(residuals), 1)
        Sigma_a = (1.0 - self.alpha) * S + self.alpha * np.diag(np.diag(S)) + self.eps * np.eye(D)
        # Symmetric inverse square root of Sigma_a
        evals_s, evecs_s = np.linalg.eigh(Sigma_a)
        evals_s = np.maximum(evals_s, self.eps)
        inv_sqrt = (evecs_s / np.sqrt(evals_s)[None, :]) @ evecs_s.T  # (D, D)

        # Rotate into principal signal directions of whitened templates
        T_c = templates.astype(np.float64) - templates.mean(axis=0, keepdims=True)
        T_w = T_c @ inv_sqrt
        C_sig = (T_w.T @ T_w) / max(len(T_w), 1)
        _, U_sig = np.linalg.eigh(C_sig)
        U_sig = U_sig[:, ::-1]  # descending signal variance
        self.W = (inv_sqrt @ U_sig).astype(np.float64)  # (D, D)

        # Base single-trial noise variance per eigen-direction
        res_w = residuals.astype(np.float64) @ self.W
        self.V_base = (res_w ** 2).mean(axis=0)
        return self

    def fit_calibration(
        self,
        Y_cal: np.ndarray,
        Mu_cal: np.ndarray,
        V_cal: Optional[np.ndarray] = None,
        n_trials: float = 1.0,
        min_b: float = 0.0,
    ):
        """Estimate per-direction slope b_k, intercept a_k, and model-error variance H_k on held-out proxy."""
        Yw = Y_cal.astype(np.float64) @ self.W  # (N, D)
        Mw = Mu_cal.astype(np.float64) @ self.W  # (N, D)
        y_m = Yw.mean(axis=0)
        m_m = Mw.mean(axis=0)
        yc = Yw - y_m
        mc = Mw - m_m
        var_m = (mc ** 2).mean(axis=0)
        cov_ym = (yc * mc).mean(axis=0)
        b = np.where(var_m > 1e-8, cov_ym / var_m, 0.0)
        b = np.maximum(b, min_b)
        a = y_m - b * m_m
        err_tot = ((Yw - (a[None, :] + b[None, :] * Mw)) ** 2).mean(axis=0)
        V_ref = self.V_base if V_cal is None else V_cal
        H = np.maximum(0.0, err_tot - V_ref / float(n_trials))
        self.a = a
        self.b = b
        self.H = H
        return self

    def score_ll(
        self,
        Y_query: np.ndarray,
        Mu_cand: np.ndarray,
        V_query: Optional[np.ndarray] = None,
        n_trials: float = 1.0,
        kappa: float = 1.0,
        use_calibration: bool = True,
        robust_df: Optional[float] = None,
        gain_sigma: float = 0.0,
        prior_gain: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return exact log-likelihood matrix (N_query, M_cand).

        Supports:
        - Standard calibrated Gaussian likelihood (gain_sigma=0, robust_df=None)
        - Exact Bayesian multiplicative trial-gain marginalization (gain_sigma > 0):
            y | (c, g) ~ N(g * mu_c, Sigma),  g ~ N(g0_t, gain_sigma^2)
          solved in closed form via Sherman-Morrison + Matrix Determinant Lemma!
        - Heavy-tail Multivariate Student-t log-likelihood (robust_df > 0) for saccade/blink robustness.
        """
        Yw = Y_query.astype(np.float64) @ self.W  # (N, D)
        Mw = Mu_cand.astype(np.float64) @ self.W  # (M, D)
        V = self.V_base if V_query is None else V_query
        if use_calibration and self.b is not None:
            # Subtract intercept a from Yw so multiplicative gain scales the pure visual signal b * Mw!
            Yc = Yw - self.a[None, :]
            pred = self.b[None, :] * Mw
            var = np.maximum(V / float(n_trials) + float(kappa) * self.H, 1e-5)
        else:
            Yc = Yw
            pred = Mw
            var = np.maximum(V / float(n_trials), 1e-5)

        inv_std = 1.0 / np.sqrt(var)
        Yq_s = Yc * inv_std[None, :]  # (N, D)
        P_s = pred * inv_std[None, :]  # (M, D)

        y_norm2 = (Yq_s ** 2).sum(axis=1)[:, None]  # (N, 1)
        p_norm2 = (P_s ** 2).sum(axis=1)[None, :]  # (1, M)
        yp = Yq_s @ P_s.T  # (N, M)

        if prior_gain is not None:
            g0 = np.asarray(prior_gain, dtype=np.float64)[:, None]  # (N, 1)
        else:
            g0 = 1.0

        # Squared Mahalanobis distance ||Yq_s - g0 * P_s||^2
        d2 = np.maximum(y_norm2 + (g0 ** 2) * p_norm2 - 2.0 * g0 * yp, 0.0)

        if gain_sigma > 0.0:
            # Exact Sherman-Morrison Bayesian marginalization of g ~ N(g0, gain_sigma^2):
            # dot(P_s, Yq_s - g0 * P_s) = yp - g0 * p_norm2
            sg2 = float(gain_sigma) ** 2
            proj = yp - g0 * p_norm2
            denom = 1.0 + sg2 * p_norm2  # (1, M)
            d2_marg = np.maximum(d2 - (sg2 * (proj ** 2)) / denom, 0.0)
            logdet = np.log(denom)  # (1, M)
            if robust_df is not None and robust_df > 0:
                D = Yw.shape[1]
                ll = -0.5 * (robust_df + D) * np.log1p(d2_marg / robust_df) - 0.5 * logdet
            else:
                ll = -0.5 * (d2_marg + logdet)
        else:
            if robust_df is not None and robust_df > 0:
                D = Yw.shape[1]
                ll = -0.5 * (robust_df + D) * np.log1p(d2 / robust_df)
            else:
                ll = -0.5 * d2
        return ll.astype(np.float32)

    def estimate_trial_var_from_block(self, Y_trials: np.ndarray) -> np.ndarray:
        """Estimate per-eigen-direction single-trial noise variance V from multi-trial test block (N, K, D)."""
        K = Y_trials.shape[1]
        assert K >= 2
        res = (Y_trials - Y_trials.mean(axis=1, keepdims=True)).reshape(-1, Y_trials.shape[-1])
        res_w = res.astype(np.float64) @ self.W
        return (res_w ** 2).mean(axis=0) * (K / (K - 1.0))


# --- from v1_encoder.py
def compute_whitener(residuals: np.ndarray, alpha: float = 0.60, eps: float = 1e-3) -> np.ndarray:
    """Compute Sigma_a^{-1/2} where Sigma_a = (1 - alpha) * S + alpha * diag(S)."""
    D = residuals.shape[1]
    S = (residuals.T.astype(np.float64) @ residuals.astype(np.float64)) / max(len(residuals), 1)
    Sigma = (1.0 - alpha) * S + alpha * np.diag(np.diag(S)) + eps * np.eye(D)
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.maximum(evals, eps)
    inv_sqrt = (evecs / np.sqrt(evals)[None, :]) @ evecs.T
    return inv_sqrt.astype(np.float32)


# --- from session_adapt.py
def detect_train_sess_unit_mask(ev_raw_sessions: List[np.ndarray], ratio_thresh: float = 4.0) -> np.ndarray:
    """Detect severe recording-artifact (session, unit) pairs across training sessions (purely unsupervised!).

    Returns float32 mask (S, U) with 1.0 for healthy (session, unit) pairs and 0.0 for severe artifacts
    (e.g., mice2 session4 unit 56 at 241 Hz vs 0.25 Hz median!).
    """
    rates = np.stack([ev.mean(axis=tuple(range(ev.ndim - 2))).mean(axis=-1) for ev in ev_raw_sessions], axis=0)  # (S, U)
    med = np.median(rates, axis=0, keepdims=True)
    ratio = (rates + 0.05) / (med + 0.05)
    bad = (ratio > ratio_thresh) | (ratio < 1.0 / ratio_thresh)
    mask = np.ones_like(rates, dtype=np.float32)
    mask[bad] = 0.0
    return mask


# --- from prod_common.py
def fit_sinkhorn_temp_nll(
    ll: np.ndarray,
    gt_idx: np.ndarray,
    n_iters: int = 40,
    device: str = "cuda:0",
    refine: bool = True,
) -> float:
    """Fit global temperature T > 0 minimizing exact Sinkhorn doubly-stochastic posterior NLL.

    Uses GPU-resident log-domain Sinkhorn with 2-stage coarse grid + log-space golden-section
    refinement (<0.05% relative precision, eliminating the +-0.03 jitter of a 28-point grid).
    """
    use_gpu = str(device).startswith(("cuda", "mps"))
    if use_gpu:
        with torch.inference_mode():
            L_base = torch.as_tensor(ll, dtype=torch.float32, device=device)
            N, M = L_base.shape
            gt_t = torch.as_tensor(gt_idx, dtype=torch.long, device=device)
            rows_t = torch.arange(N, device=device)
            if M > N:
                log_r = torch.zeros(N + 1, dtype=torch.float32, device=device)
                log_r[-1] = float(np.log(float(M - N)))
                zero_row = torch.zeros((1, M), dtype=torch.float32, device=device)

            def eval_nll(t_val: float) -> float:
                L = L_base / max(float(t_val), 1e-6)
                if M == N:
                    L = L - L.max(dim=1, keepdim=True).values
                    log_u = torch.zeros(N, dtype=torch.float32, device=device)
                    log_v = torch.zeros(M, dtype=torch.float32, device=device)
                    for _ in range(n_iters):
                        log_u = -torch.logsumexp(L + log_v[None, :], dim=1)
                        log_v = -torch.logsumexp(L + log_u[:, None], dim=0)
                    P = torch.exp(L + log_u[:, None] + log_v[None, :])
                else:
                    assert M > N, "Rectangular Sinkhorn requires M >= N"
                    L_pad = torch.cat([L - L.max(dim=1, keepdim=True).values, zero_row], dim=0)
                    log_u = torch.zeros(N + 1, dtype=torch.float32, device=device)
                    log_v = torch.zeros(M, dtype=torch.float32, device=device)
                    for _ in range(n_iters):
                        log_u = log_r - torch.logsumexp(L_pad + log_v[None, :], dim=1)
                        log_v = -torch.logsumexp(L_pad + log_u[:, None], dim=0)
                    P = torch.exp(L_pad[:N] + log_u[:N, None] + log_v[None, :])
                P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)
                return float(-torch.log(P[rows_t, gt_t].clamp_min(1e-12)).mean().item())
    else:
        rows = np.arange(len(gt_idx))

        def eval_nll(t_val: float) -> float:
            P = sinkhorn_log(ll, temp=float(t_val), n_iters=n_iters, device=device)
            return float(-np.log(np.maximum(P[rows, gt_idx], 1e-12)).mean())

    grid = np.geomspace(0.04, 16.0, 36) if refine else np.geomspace(0.20, 4.0, 28)
    nlls = [eval_nll(float(t)) for t in grid]
    best_i = int(np.argmin(nlls))
    best_t = float(grid[best_i])
    best_nll = nlls[best_i]
    if not refine:
        return best_t

    a = float(np.log(grid[max(0, best_i - 1)]))
    b = float(np.log(grid[min(len(grid) - 1, best_i + 1)]))
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    invphi2 = (3.0 - np.sqrt(5.0)) / 2.0
    c = a + invphi2 * (b - a)
    d = a + invphi * (b - a)
    fc = eval_nll(float(np.exp(c)))
    fd = eval_nll(float(np.exp(d)))
    for _ in range(12):
        if fc < fd:
            b, d, fd = d, c, fc
            c = a + invphi2 * (b - a)
            fc = eval_nll(float(np.exp(c)))
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = eval_nll(float(np.exp(d)))
    mid = 0.5 * (a + b)
    for cand_log, cand_f in ((c, fc), (d, fd), (mid, eval_nll(float(np.exp(mid))))):
        if cand_f < best_nll:
            best_nll, best_t = cand_f, float(np.exp(cand_log))
    return best_t


def fit_global_temp_nll(
    ll: np.ndarray,
    gt_idx: np.ndarray,
    device: str = "cuda:0",
    refine: bool = True,
) -> float:
    """Single global scalar NLL temperature T > 0 (preserves heteroscedastic per-row SNR!).

    Uses a 2-stage log-space coarse grid + golden-section refinement (<0.05% relative precision)
    to eliminate grid-discretization jitter.
    """
    use_gpu = str(device).startswith(("cuda", "mps"))
    dev = device if use_gpu else "cpu"
    with torch.inference_mode():
        Lt = torch.as_tensor(ll, dtype=torch.float32, device=dev)
        Lt = Lt - Lt.mean(dim=1, keepdim=True)
        gt_t = torch.as_tensor(gt_idx, dtype=torch.long, device=dev)
        rows = torch.arange(len(gt_idx), device=dev)
        gt_v = Lt[rows, gt_t]

        def eval_nll(t_val: float) -> float:
            inv_t = 1.0 / max(float(t_val), 1e-6)
            return float((torch.logsumexp(Lt * inv_t, dim=1) - gt_v * inv_t).mean().item())

        grid = np.geomspace(0.15, 32.0, 72)
        nlls = [eval_nll(float(t)) for t in grid]
        best_i = int(np.argmin(nlls))
        best_t = float(grid[best_i])
        best_nll = nlls[best_i]
        if not refine:
            return best_t

        a = float(np.log(grid[max(0, best_i - 1)]))
        b = float(np.log(grid[min(len(grid) - 1, best_i + 1)]))
        invphi = (np.sqrt(5.0) - 1.0) / 2.0
        invphi2 = (3.0 - np.sqrt(5.0)) / 2.0
        c = a + invphi2 * (b - a)
        d = a + invphi * (b - a)
        fc = eval_nll(float(np.exp(c)))
        fd = eval_nll(float(np.exp(d)))
        for _ in range(12):
            if fc < fd:
                b, d, fd = d, c, fc
                c = a + invphi2 * (b - a)
                fc = eval_nll(float(np.exp(c)))
            else:
                a, c, fc = c, d, fd
                d = a + invphi * (b - a)
                fd = eval_nll(float(np.exp(d)))
        for cand_log, cand_f in ((c, fc), (d, fd), (0.5 * (a + b), eval_nll(float(np.exp(0.5 * (a + b)))))):
            if cand_f < best_nll:
                best_nll, best_t = cand_f, float(np.exp(cand_log))
        return best_t


def fit_eb_weights(
    W: np.ndarray,
    Y_cal: np.ndarray,
    src_cal_list: List[np.ndarray],
    ridge_w: float = 50.0,
) -> np.ndarray:
    """Fit non-negative per-eigen-direction James-Stein EB weights (D, K_src) strictly on held-out calibration proxy."""
    K_src = len(src_cal_list)
    D = W.shape[1]
    Yw = Y_cal.astype(np.float64) @ W
    S_cal = np.stack([s.astype(np.float64) @ W for s in src_cal_list], axis=0)  # (K, N, D)
    prior_w = np.zeros(K_src, dtype=np.float64)
    prior_w[0] = 1.0
    reg = ridge_w * np.eye(K_src, dtype=np.float64)
    W_eb = np.zeros((D, K_src), dtype=np.float64)
    for d in range(D):
        X = S_cal[:, :, d].T
        y = Yw[:, d]
        w = np.linalg.solve(X.T @ X + reg, X.T @ y + ridge_w * prior_w)
        W_eb[d] = np.maximum(w, 0.0)
    return W_eb.astype(np.float32)


def apply_eb_weights(W: np.ndarray, W_eb: np.ndarray, src_list: List[np.ndarray], W_inv: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply saved per-eigen-direction EB weights (D, K_src) to source templates [enc, emp1, ...]."""
    S_w = np.stack([s.astype(np.float64) @ W for s in src_list], axis=-1)  # (M, D, K)
    out_w = np.einsum("mdk,dk->md", S_w, W_eb.astype(np.float64))
    if W_inv is None:
        W_inv = np.linalg.inv(W)
    return (out_w @ W_inv).astype(np.float32)


# --- from v6_cross_mouse.py
class ConvNeXtSEBlock2D(nn.Module):
    """Large-kernel depthwise ConvNeXt block with SE channel gating (compact, wide surround RF)."""

    def __init__(self, ch: int, dw_k: int = 7, exp: int = 2):
        super().__init__()
        pad = dw_k // 2
        mid = ch * exp
        self.dw = nn.Conv2d(ch, ch, dw_k, padding=pad, groups=ch, bias=False)
        self.bn = nn.BatchNorm2d(ch)
        self.pw1 = nn.Conv2d(ch, mid, 1, bias=True)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(mid, ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.se = SEBlock2D(ch, reduction=4)
        self.gamma = nn.Parameter(torch.full((1, ch, 1, 1), 0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.dw(x))
        h = self.pw2(self.act(self.pw1(h)))
        h = self.se(self.bn2(h))
        return x + self.gamma * h


class SharedVisualCoreV6(nn.Module):
    """Higher-capacity multi-scale 64->32->16 visual backbone shared across BOTH mice."""

    def __init__(self, in_ch: int = 13, fine_ch: int = 64, core_ch: int = 128):
        super().__init__()
        self.in_ch = in_ch
        self.fine_ch = fine_ch
        self.core_ch = core_ch

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_ch, 48, 7, padding=3, bias=False),
            nn.BatchNorm2d(48),
            nn.ELU(inplace=True),
            nn.Conv2d(48, fine_ch, 5, padding=2, bias=False),
            nn.BatchNorm2d(fine_ch),
            nn.ELU(inplace=True),
            nn.AvgPool2d(2),  # 32x32
            ConvNeXtSEBlock2D(fine_ch, dw_k=7, exp=2),
            SEResBlock2D(fine_ch, dilation=1),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(fine_ch, core_ch, 5, padding=2, bias=False),
            nn.BatchNorm2d(core_ch),
            nn.ELU(inplace=True),
            nn.AvgPool2d(2),  # 16x16
            ConvNeXtSEBlock2D(core_ch, dw_k=7, exp=2),
            SEResBlock2D(core_ch, dilation=1),
            SEResBlock2D(core_ch, dilation=2),
        )

    def forward(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f32 = self.stage1(imgs)            # (N, fine_ch, 32, 32)
        f16 = self.stage2(f32).flatten(2)  # (N, core_ch, 256)
        return f32, f16


class Gaussian2DMouseReadout(nn.Module):
    """Low-DOF 2-lobe signed anisotropic 2D Gaussian + sharp 32x32 fine RF (+ optional regularized residual)."""

    def __init__(
        self,
        n_units: int,
        n_bins: int,
        n_sessions: int,
        fine_ch: int = 64,
        core_ch: int = 128,
        temp_rank: int = 6,
        use_surround: bool = True,
        use_sp_resid: bool = True,
    ):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.n_sessions = n_sessions
        self.fine_ch = fine_ch
        self.core_ch = core_ch
        self.temp_rank = temp_rank
        self.use_surround = use_surround
        self.use_sp_resid = use_sp_resid

        for sz in (32, 16):
            g1 = torch.linspace(-1.0, 1.0, sz)
            gy, gx = torch.meshgrid(g1, g1, indexing="ij")
            self.register_buffer(f"gy_{sz}", gy.reshape(1, sz * sz))
            self.register_buffer(f"gx_{sz}", gx.reshape(1, sz * sz))

        # Lurz/Sensorium init: near (0,0) with wide initial sigma (~0.75) so every unit gets strong Ep-0 grad!
        self.raw_mu = nn.Parameter(torch.randn(n_units, 2) * 0.05)
        self.raw_sig = nn.Parameter(torch.full((n_units, 2), 0.05))
        self.raw_rho = nn.Parameter(torch.zeros(n_units))
        # Second lobe (offset ON/OFF subfield or inhibitory surround)
        self.raw_dmu2 = nn.Parameter(torch.zeros(n_units, 2)) if use_surround else None
        self.raw_sig2 = nn.Parameter(torch.full((n_units, 2), 0.30)) if use_surround else None
        self.surr_w = nn.Parameter(torch.zeros(n_units)) if use_surround else None
        self.sp16_resid = nn.Parameter(torch.zeros(n_units, 256)) if use_sp_resid else None

        self.feat_w = nn.Parameter(torch.randn(n_units, core_ch, temp_rank) * (1.0 / math.sqrt(core_ch)))
        self.fine_w = nn.Parameter(torch.randn(n_units, fine_ch, temp_rank) * (0.5 / math.sqrt(fine_ch)))
        self.temp_basis = nn.Parameter(torch.randn(temp_rank, n_bins) * (1.0 / math.sqrt(temp_rank)))
        self.temp_delta = nn.Parameter(torch.zeros(n_units, temp_rank, n_bins))
        self.shared_bias = nn.Parameter(torch.zeros(n_units, n_bins))

        self.sess_d_mu = nn.Parameter(torch.zeros(n_sessions, n_units, 2))
        self.sess_d_feat = nn.Parameter(torch.zeros(n_sessions, n_units, core_ch, temp_rank))
        self.sess_d_fine = nn.Parameter(torch.zeros(n_sessions, n_units, fine_ch, temp_rank))
        self.sess_gain = nn.Parameter(torch.ones(n_sessions, n_units, n_bins))
        self.sess_bias = nn.Parameter(torch.zeros(n_sessions, n_units, n_bins))

    def _gaussian_masks(self, mu: torch.Tensor, sig: torch.Tensor, rho: torch.Tensor, sz: int) -> torch.Tensor:
        gy = getattr(self, f"gy_{sz}")
        gx = getattr(self, f"gx_{sz}")
        dy = (gy - mu[..., 0:1]) / sig[..., 0:1]
        dx = (gx - mu[..., 1:2]) / sig[..., 1:2]
        r = rho[..., None]
        inv_omr2 = 1.0 / (1.0 - r * r).clamp_min(0.25)
        q = (dy * dy - 2.0 * r * dy * dx + dx * dx) * inv_omr2
        return torch.softmax(-0.5 * q, dim=-1)

    def get_rf_params(self, d_mu: Optional[torch.Tensor] = None, d_raw_sig: Optional[torch.Tensor] = None):
        mu0 = 0.90 * torch.tanh(self.raw_mu)
        mu = (mu0 + 0.25 * torch.tanh(d_mu)).clamp(-0.95, 0.95) if d_mu is not None else mu0
        rs = self.raw_sig + d_raw_sig if d_raw_sig is not None else self.raw_sig
        sig = (F.softplus(rs) + 0.05).clamp(max=1.10)
        rho = 0.65 * torch.tanh(self.raw_rho)
        return mu, sig, rho

    def build_spatial_masks(
        self,
        sess_idx: Optional[int] = None,
        all_sessions: bool = False,
        d_mu_override: Optional[torch.Tensor] = None,
        d_raw_sig_override: Optional[torch.Tensor] = None,
        d_surr_override: Optional[torch.Tensor] = None,
        d_sp_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if all_sessions:
            mu, sig, rho = self.get_rf_params(d_mu=self.sess_d_mu)
            sig_e = sig[None].expand(self.n_sessions, -1, -1)
            rho_e = rho[None].expand(self.n_sessions, -1)
            g32 = self._gaussian_masks(mu, (sig_e * 0.55).clamp(min=0.04), rho_e, 32)
            g16 = self._gaussian_masks(mu, sig_e, rho_e, 16)
            if self.use_surround:
                mu2 = (mu + 0.35 * torch.tanh(self.raw_dmu2)[None]).clamp(-0.95, 0.95)
                sig2 = (F.softplus(self.raw_sig2) + 0.08).clamp(max=1.4)[None].expand(self.n_sessions, -1, -1)
                g16_s = self._gaussian_masks(mu2, sig2, rho_e, 16)
                sp16 = g16 + self.surr_w[None, :, None] * g16_s
            else:
                sp16 = g16
            if self.use_sp_resid:
                sp16 = sp16 + self.sp16_resid[None]
            return g32, sp16

        if d_mu_override is not None:
            d_mu = d_mu_override
        elif sess_idx is not None:
            d_mu = self.sess_d_mu[sess_idx]
        else:
            d_mu = None
        mu, sig, rho = self.get_rf_params(d_mu=d_mu, d_raw_sig=d_raw_sig_override)
        g32 = self._gaussian_masks(mu, (sig * 0.55).clamp(min=0.04), rho, 32)
        g16 = self._gaussian_masks(mu, sig, rho, 16)
        if self.use_surround:
            sw = (self.surr_w + d_surr_override) if d_surr_override is not None else self.surr_w
            mu2 = (mu + 0.35 * torch.tanh(self.raw_dmu2)).clamp(-0.95, 0.95)
            sig2 = (F.softplus(self.raw_sig2) + 0.08).clamp(max=1.4)
            g16_s = self._gaussian_masks(mu2, sig2, rho, 16)
            sp16 = g16 + sw[:, None] * g16_s
        else:
            sp16 = g16
        if self.use_sp_resid:
            sp16 = sp16 + self.sp16_resid
        if d_sp_override is not None:
            sp16 = sp16 + d_sp_override
        return g32, sp16

    def forward_single(self, f32: torch.Tensor, f16: torch.Tensor, sess_idx: Optional[int] = None) -> torch.Tensor:
        sp32, sp16 = self.build_spatial_masks(sess_idx=sess_idx)
        hf = torch.einsum("ncp,up->nuc", f32.flatten(2), sp32)
        hc = torch.einsum("ncp,up->nuc", f16, sp16)
        fw = self.feat_w if sess_idx is None else (self.feat_w + self.sess_d_feat[sess_idx])
        fnw = self.fine_w if sess_idx is None else (self.fine_w + self.sess_d_fine[sess_idx])
        z = torch.einsum("nuc,ucr->nur", hc, fw) + torch.einsum("nuc,ucr->nur", hf, fnw)
        T = self.temp_basis[None] + self.temp_delta
        y = torch.einsum("nur,urb->nub", z, T) + self.shared_bias[None]
        if sess_idx is not None:
            y = y * self.sess_gain[sess_idx][None] + self.sess_bias[sess_idx][None]
        return y

    def reg_loss(self, l2_delta: float = 800.0, l2_temp_delta: float = 0.2) -> torch.Tensor:
        loss = l2_delta * (self.sess_d_feat.square().mean() + self.sess_d_fine.square().mean())
        loss = loss + 2.0 * self.sess_d_mu.square().mean()
        loss = loss + 0.05 * ((self.sess_gain - 1.0).square().mean() + self.sess_bias.square().mean())
        loss = loss + l2_temp_delta * self.temp_delta.square().mean()
        if self.use_surround:
            loss = loss + 0.02 * self.surr_w.square().mean()
        if self.use_sp_resid:
            loss = loss + 0.08 * self.sp16_resid.abs().mean() + 2.0 * self.sp16_resid.square().mean()
        return loss


class V6CrossMouseModel(nn.Module):
    """Shared higher-capacity multi-scale visual core with per-mouse Gaussian2D parametric RF readouts."""

    def __init__(
        self,
        mouse_specs: Dict[str, Tuple[int, int, int]],  # {mouse: (n_units, n_bins, n_sessions)}
        in_ch: int = 13,
        fine_ch: int = 64,
        core_ch: int = 128,
        temp_rank: int = 6,
        use_surround: bool = True,
        use_sp_resid: bool = False,
    ):
        super().__init__()
        self.mouse_specs = dict(mouse_specs)
        self.in_ch = in_ch
        self.fine_ch = fine_ch
        self.core_ch = core_ch
        self.temp_rank = temp_rank
        self.use_surround = use_surround
        self.use_sp_resid = use_sp_resid

        self.core = SharedVisualCoreV6(in_ch=in_ch, fine_ch=fine_ch, core_ch=core_ch)
        self.readouts = nn.ModuleDict({
            m: Gaussian2DMouseReadout(
                n_units=U, n_bins=B, n_sessions=S,
                fine_ch=fine_ch, core_ch=core_ch, temp_rank=temp_rank,
                use_surround=use_surround, use_sp_resid=use_sp_resid,
            )
            for m, (U, B, S) in mouse_specs.items()
        })

    def forward_core(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.core(imgs)


def _eocf_aux_loss_v6(pred_w, yb_w, O_tr_t, idx, tau_m: float, lam_aux: float, D: int) -> torch.Tensor:
    yn2 = yb_w.square().sum(dim=-1, keepdim=True)
    pn2 = pred_w.square().sum(dim=-1).unsqueeze(1)
    d2 = (yn2 + pn2 - 2.0 * torch.bmm(yb_w, pred_w.transpose(1, 2))).clamp_min(0.0)
    logits = -0.5 * d2 / float(tau_m)
    O_b = O_tr_t[idx[None, :], idx[:, None]]
    P_b = torch.softmax(logits, dim=-1)
    loss_raw = (100.0 - (P_b * O_b[None]).sum(dim=-1)).mean() / 100.0
    return (float(lam_aux) / float(D)) * loss_raw


def train_v6_cross_mouse(
    raw_1ch: np.ndarray,
    mouse_train_packs: Dict[str, dict],  # {mouse: {"Y_list", "W", "init_shifts", "su_mask", "U", "B"}}
    train_char_idx: np.ndarray,
    frontend: DifferentiableGaborDoG,
    O_dir: Optional[np.ndarray] = None,
    lam_aux: float = 50.0,
    tau_m: float = 6.0,
    fine_ch: int = 64,
    core_ch: int = 128,
    use_surround: bool = True,
    use_sp_resid: bool = True,
    epochs: int = 90,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: str = "cuda:0",
    log=None,  # added: per-epoch loss callback
) -> Tuple[V6CrossMouseModel, Dict[str, np.ndarray]]:
    """Joint cross-mouse (or single-mouse ablation) SessionSTN_v2 trainer with Gaussian2D RF + optional eocf_t6.

    Accumulates gradients cleanly mouse-by-mouse so peak VRAM stays <= 2.2 GB!
    """
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)

    mice = list(mouse_train_packs.keys())
    N_tr = len(train_char_idx)
    mouse_specs = {
        m: (int(mouse_train_packs[m]["U"]), int(mouse_train_packs[m]["B"]), len(mouse_train_packs[m]["Y_list"]))
        for m in mice
    }
    model = V6CrossMouseModel(
        mouse_specs=mouse_specs, in_ch=frontend.out_ch,
        fine_ch=fine_ch, core_ch=core_ch, temp_rank=6,
        use_surround=use_surround, use_sp_resid=use_sp_resid,
    ).to(device)

    raw_t = torch.as_tensor(raw_1ch[train_char_idx], dtype=torch.float32, device=device)
    O_tr_t = (
        torch.as_tensor(O_dir[np.ix_(train_char_idx, train_char_idx)], dtype=torch.float32, device=device)
        if (O_dir is not None and lam_aux > 0.0) else None
    )

    gpu_m = {}
    stn_params = []
    for m in mice:
        pk = mouse_train_packs[m]
        U, B, S = mouse_specs[m]
        D = U * B
        n_reps = pk["Y_list"][0].shape[1]
        init_c = pk["init_shifts"][:, :2].astype(np.float32) - pk["init_shifts"][:, :2].mean(axis=0, keepdims=True)
        s_dy = nn.Parameter(torch.as_tensor(init_c[:, 0], dtype=torch.float32, device=device))
        s_dx = nn.Parameter(torch.as_tensor(init_c[:, 1], dtype=torch.float32, device=device))
        stn_params.extend([s_dy, s_dx])
        Ys_t = torch.stack([
            torch.as_tensor(Y[train_char_idx].reshape(N_tr, n_reps, D), dtype=torch.float32, device=device)
            for Y in pk["Y_list"]
        ], dim=0)
        W_t = torch.as_tensor(pk["W"], dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(np.repeat(pk["su_mask"].astype(np.float32), B, axis=1)[:, None, :], dtype=torch.float32, device=device)
        gpu_m[m] = {
            "U": U, "B": B, "S": S, "D": D, "n_reps": n_reps,
            "s_dy": s_dy, "s_dx": s_dx, "Ys_t": Ys_t, "W_t": W_t, "mask_t": mask_t,
            "sess_ar": torch.arange(S, device=device)[:, None],
        }

    steps_per_ep = max(1, (N_tr + batch_size - 1) // batch_size)
    # Give parametric Gaussian RF centers/scales slightly faster learning rate so RFs lock onto stroke regions rapidly!
    rf_param_ids = set()
    rf_params, other_params = [], []
    for name, p in model.named_parameters():
        if any(k in name for k in ("raw_mu", "raw_sig", "raw_rho", "raw_dmu2", "raw_sig2", "surr_w")):
            rf_params.append(p)
            rf_param_ids.add(id(p))
        else:
            other_params.append(p)
    opt_m = torch.optim.AdamW([
        {"params": other_params, "lr": lr, "weight_decay": 1e-4},
        {"params": rf_params, "lr": lr * 3.0, "weight_decay": 0.0},
    ])
    sched_m = torch.optim.lr_scheduler.OneCycleLR(
        opt_m, max_lr=[lr, lr * 3.0], epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos",
    )
    stn_warmup = 12
    opt_stn = torch.optim.Adam(stn_params, lr=1.5e-2)
    sched_stn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stn, T_max=max(epochs - stn_warmup, 1), eta_min=5e-4)

    ema_params, ema_stn = None, None
    ema_start = int(epochs * 0.55)
    ema_decay = 0.992
    w_mouse = 1.0 / float(len(mice))

    model.train()
    for ep in range(epochs):
        stn_active = (ep >= stn_warmup)
        for p in stn_params:
            p.requires_grad_(stn_active)
        perm = torch.randperm(N_tr, device=device)
        ep_loss = 0.0
        for start in range(0, N_tr, batch_size):
            idx = perm[start:start + batch_size]
            B_sz = len(idx)
            rb = raw_t[idx]

            opt_m.zero_grad(set_to_none=True)
            if stn_active:
                opt_stn.zero_grad(set_to_none=True)

            # Accumulate exact balanced gradient per (mouse, session) -> peak VRAM <= 0.9 GB!
            for m in mice:
                gm = gpu_m[m]
                S, D = gm["S"], gm["D"]
                jy = torch.randint(-1, 2, (B_sz,), device=device).float()
                jx = torch.randint(-1, 2, (B_sz,), device=device).float()
                w_ms = w_mouse / float(S)

                for s in range(S):
                    dy_c = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
                    dx_c = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
                    xb_s = frontend(warp_raw_bicubic(rb, dy_c[s] + jy, dx_c[s] + jx))
                    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                        f32_s, f16_s = model.core(xb_s)
                    pred_s = model.readouts[m].forward_single(f32_s.float(), f16_s.float(), sess_idx=s).reshape(B_sz, D)
                    reps_s = torch.randint(0, gm["n_reps"], (B_sz,), device=device)
                    yb_s = gm["Ys_t"][s, idx, reps_s]
                    m_s = gm["mask_t"][s]  # (1, D)
                    pred_w = torch.matmul(pred_s * m_s, gm["W_t"])
                    yb_w = torch.matmul(yb_s * m_s, gm["W_t"])
                    loss_ms = (pred_w - yb_w).square().mean()
                    if O_tr_t is not None and lam_aux > 0.0 and ep >= 8 and B_sz >= 8:
                        loss_ms = loss_ms + _eocf_aux_loss_v6(pred_w[None], yb_w[None], O_tr_t, idx, tau_m, lam_aux, D)
                    (w_ms * loss_ms).backward()
                    ep_loss = ep_loss + w_ms * loss_ms.detach()
                (w_mouse * model.readouts[m].reg_loss(l2_delta=800.0)).backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_m.step()
            sched_m.step()
            if stn_active:
                torch.nn.utils.clip_grad_norm_(stn_params, 2.0)
                opt_stn.step()

            if ep >= ema_start:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                        ema_stn = [p.detach().clone() for p in stn_params]
                    else:
                        for ep_p, p in zip(ema_params, model.parameters()):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
                        for es_p, p in zip(ema_stn, stn_params):
                            es_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
        if stn_active:
            sched_stn.step()
        if log is not None:
            log(ep, float(ep_loss) / steps_per_ep)

    if ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
            for p, es_p in zip(stn_params, ema_stn):
                p.copy_(es_p)

    # Exact BN stats refresh across all mice canonical shifts
    shifts_out = {}
    with torch.no_grad():
        model.train()
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.reset_running_stats()
                mod.momentum = None
        for m in mice:
            gm = gpu_m[m]
            S = gm["S"]
            dy_f = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
            dx_f = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
            shifts_out[m] = torch.stack([dy_f, dx_f], dim=1).cpu().numpy().astype(np.float32)
            for s in range(S):
                for start in range(0, N_tr, 128):
                    rb = raw_t[start:start + 128]
                    xb = frontend(warp_raw_bicubic(rb, dy_f[s], dx_f[s]))
                    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                        model.core(xb)
        model.eval()

    del raw_t, gpu_m
    if O_tr_t is not None:
        del O_tr_t
    torch.cuda.empty_cache()
    return model, shifts_out


@torch.inference_mode()
def predict_v6_tta(
    models: List[V6CrossMouseModel],
    mouse: str,
    raw_1ch: np.ndarray,
    frontend: DifferentiableGaborDoG,
    dy: float,
    dx: float,
    sess_idx: Optional[int] = None,
    per_model_shifts: Optional[List[Tuple[float, float]]] = None,
    tta: bool = True,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    N = len(raw_1ch)
    ro0 = models[0].readouts[mouse]
    D = ro0.n_units * ro0.n_bins
    out = np.zeros((N, D), dtype=np.float32)
    shifts = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)] if tta else [(0, 0)]
    for mi, m in enumerate(models):
        m.eval()
        ro = m.readouts[mouse]
        by, bx = (dy + per_model_shifts[mi][0], dx + per_model_shifts[mi][1]) if per_model_shifts is not None else (dy, dx)
        for st in range(0, N, batch_size):
            rb0 = torch.as_tensor(raw_1ch[st:st + batch_size], dtype=torch.float32, device=device)
            acc = torch.zeros((len(rb0), D), dtype=torch.float32, device=device)
            for oy, ox in shifts:
                xb = frontend(warp_raw_bicubic(rb0, torch.tensor(float(by + oy), device=device), torch.tensor(float(bx + ox), device=device)))
                with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                    f32, f16 = m.core(xb)
                y = ro.forward_single(f32.float(), f16.float(), sess_idx=sess_idx)
                acc += y.reshape(len(rb0), D) / len(shifts)
            out[st:st + batch_size] += acc.cpu().numpy() / len(models)
    return out
