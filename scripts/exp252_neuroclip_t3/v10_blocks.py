"""NeuroCLIP building blocks from the public SiClink v10 bundle.

Source: Kaggle dataset shipeixing/siclink-v10-lb63-03739-open-solution (AlexBingo), code licensed Apache-2.0.
Functions are copied unchanged except that CUDA-only autocast and device checks also accept Apple MPS,
and train_neuroclip can report its loss and learn the session image shifts.
"""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --- from siclink_core.py
def _bin_per_trial(d: dict, n_units: int, edges_ms, sr: int = 30000) -> np.ndarray:
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    edges_samp = np.asarray(edges_ms, dtype=np.float64) * (sr / 1000.0)
    n_bins = len(edges_ms) - 1
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    b_idx = np.searchsorted(edges_samp, d["spike_samples"], side="right") - 1
    valid = (b_idx >= 0) & (b_idx < n_bins)
    flat = (trial_idx[valid] * n_units + d["unit_index"][valid]) * n_bins + b_idx[valid]
    return np.bincount(flat, minlength=n_trials * n_units * n_bins).reshape(n_trials, n_units, n_bins).astype(np.float32)


def _raised_cos_per_trial(d: dict, n_units: int, centers_ms, width_ms: float, sr: int = 30000) -> np.ndarray:
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    K = len(centers_ms)
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    t_ms = d["spike_samples"].astype(np.float32) * (1000.0 / sr)
    u_idx = d["unit_index"].astype(np.int64)
    out = np.zeros((n_trials, n_units, K), dtype=np.float32)
    for k, c in enumerate(centers_ms):
        dist = np.abs(t_ms - float(c))
        m = dist < width_ms
        if m.any():
            w = 0.5 * (1.0 + np.cos(np.pi * dist[m] / width_ms))
            out[:, :, k] = np.bincount(trial_idx[m] * n_units + u_idx[m], weights=w, minlength=n_trials * n_units).reshape(n_trials, n_units)
    return out


def extract_trial_features(
    d: dict,
    n_units: int,
    rep_name: str = "rc12",
    transform: str = "anscombe",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract per-trial evoked features (N_trials, U, B) and pre-evoked [0-35ms] counts (N_trials, U, 2).

    Supported rep_name:
      - 'bin5':   5 x 42ms hard bins [40, 250]
      - 'bin10':  10 x 21ms hard bins [40, 250]
      - 'rc10':   10 smooth raised-cosine kernels centered on [42..242] ms, half-width 28ms
      - 'rc12':   12 smooth raised-cosine kernels centered on [38..245] ms, half-width 24ms
      - 'rc12_ns': 12 non-uniform physiological raised-cosine kernels denser near 45-120ms onset!
    Supported transform:
      - 'anscombe': sqrt(x + 0.375)
      - 'raw':      x
      - 'pow75':    (x + 0.1) ** 0.75
      - 'log1p':    log1p(x)
    """
    if rep_name == "bin5":
        ev = _bin_per_trial(d, n_units, np.linspace(40.0, 250.0, 6))
    elif rep_name == "bin10":
        ev = _bin_per_trial(d, n_units, np.linspace(40.0, 250.0, 11))
    elif rep_name == "rc10":
        ev = _raised_cos_per_trial(d, n_units, np.linspace(42.0, 242.0, 10), 28.0)
    elif rep_name == "rc12":
        ev = _raised_cos_per_trial(d, n_units, np.linspace(38.0, 245.0, 12), 24.0)
    elif rep_name == "rc12_ns":
        # Non-uniform physiological centers: denser in 45-125ms onset transient, broader in sustained tail
        centers = [42.0, 56.0, 70.0, 84.0, 98.0, 114.0, 132.0, 152.0, 174.0, 198.0, 222.0, 242.0]
        ev = _raised_cos_per_trial(d, n_units, centers, 24.0)
    else:
        raise ValueError(f"Unknown rep_name: {rep_name}")

    pre = _bin_per_trial(d, n_units, [0.0, 18.0, 35.0])  # (N_trials, U, 2)

    if transform == "anscombe":
        ev = np.sqrt(ev + 0.375)
        pre = np.sqrt(pre + 0.375)
    elif transform == "raw":
        pass
    elif transform == "pow75":
        ev = np.power(ev + 0.1, 0.75).astype(np.float32)
        pre = np.sqrt(pre + 0.375)
    elif transform == "log1p":
        ev = np.log1p(ev)
        pre = np.log1p(pre)
    else:
        raise ValueError(f"Unknown transform: {transform}")
    return ev.astype(np.float32), pre.astype(np.float32)


def zscore_session(X: np.ndarray, ref: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-(unit, bin) z-score across all trials in a session (or using ref stats for leak-free split).

    X shape: (..., U, B). Mean/std computed over all leading axes of ref (or X).
    """
    src = X if ref is None else ref
    axes = tuple(range(src.ndim - 2))
    mu = src.mean(axis=axes, keepdims=True)
    sd = src.std(axis=axes, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def fit_apply_causal_pre_cond(
    ev_tr_resid: np.ndarray,
    pre_tr: np.ndarray,
    ev_target: np.ndarray,
    pre_target: np.ndarray,
    n_pop_pcs: int = 8,
    ridge: float = 200.0,
) -> np.ndarray:
    """Low-variance causal pre-evoked [0-35ms] residualization (ZERO stimulus leakage!).

    Models each unit-bin's evoked noise residual from:
      1) That SAME unit's own pre-evoked [0-18, 18-35] ms activity (2 features: self-autocorrelation/refractory!)
      2) The top `n_pop_pcs` population pre-evoked PCs (global arousal/locomotion state!)
    Total parameters per unit-bin = only (2 + n_pop_pcs) ~ 10 params on ~8,000+ training trials -> zero overfit!

    Args:
      ev_tr_resid: (N_tr, U, B) evoked training noise residuals (y - char_mean)
      pre_tr:      (N_tr, U, 2) z-scored pre-evoked training features
      ev_target:   (N_te, U, B) target evoked features to denoise
      pre_target:  (N_te, U, 2) z-scored target pre-evoked features
    """
    N_tr, U, B = ev_tr_resid.shape
    N_te = ev_target.shape[0]
    P_tr = pre_tr.reshape(N_tr, U * 2).astype(np.float64)
    P_te = pre_target.reshape(N_te, U * 2).astype(np.float64)
    # Center P
    p_mu = P_tr.mean(axis=0, keepdims=True)
    P_tr_c = P_tr - p_mu
    P_te_c = P_te - p_mu
    # Top K population arousal PCs from training pre-evoked cov
    cov_p = (P_tr_c.T @ P_tr_c) / max(N_tr, 1)
    evals, evecs = np.linalg.eigh(cov_p)
    V_pop = evecs[:, -n_pop_pcs:]  # (2U, K)
    Z_pop_tr = P_tr_c @ V_pop  # (N_tr, K)
    Z_pop_te = P_te_c @ V_pop  # (N_te, K)

    out = ev_target.astype(np.float64).copy()
    # Fit compact (2 + K) -> B regression per unit!
    K_tot = 2 + n_pop_pcs
    reg = ridge * np.eye(K_tot, dtype=np.float64)
    for u in range(U):
        Xu_tr = np.concatenate([pre_tr[:, u, :].astype(np.float64), Z_pop_tr], axis=1)  # (N_tr, 2+K)
        Xu_te = np.concatenate([pre_target[:, u, :].astype(np.float64), Z_pop_te], axis=1)
        Yu_tr = ev_tr_resid[:, u, :].astype(np.float64)  # (N_tr, B)
        Wu = np.linalg.solve(Xu_tr.T @ Xu_tr + reg, Xu_tr.T @ Yu_tr)  # (2+K, B)
        out[:, u, :] -= Xu_te @ Wu
    return out.astype(np.float32)


def sinkhorn_log(ll: np.ndarray, temp: float = 1.0, n_iters: int = 40, device: str = "cuda:0") -> np.ndarray:
    """Exact log-domain Sinkhorn on square (N, N) or rectangular (N, M) log-likelihood matrix (GPU-accelerated)."""
    use_gpu = str(device).startswith(("cuda", "mps"))
    if use_gpu:
        with torch.inference_mode():
            L = torch.as_tensor(ll, dtype=torch.float32, device=device) / max(float(temp), 1e-6)
            N, M = L.shape
            if M == N:
                L = L - L.max(dim=1, keepdim=True).values
                log_u = torch.zeros(N, dtype=torch.float32, device=device)
                log_v = torch.zeros(M, dtype=torch.float32, device=device)
                for _ in range(n_iters):
                    log_u = -torch.logsumexp(L + log_v[None, :], dim=1)
                    log_v = -torch.logsumexp(L + log_u[:, None], dim=0)
                P = torch.exp(L + log_u[:, None] + log_v[None, :])
                P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)
                return P.cpu().numpy().astype(np.float32)
            else:
                assert M > N, "Rectangular Sinkhorn requires M >= N"
                L_pad = torch.cat([L - L.max(dim=1, keepdim=True).values, torch.zeros((1, M), dtype=torch.float32, device=device)], dim=0)
                log_r = torch.zeros(N + 1, dtype=torch.float32, device=device)
                log_r[-1] = float(np.log(float(M - N)))
                log_u = torch.zeros(N + 1, dtype=torch.float32, device=device)
                log_v = torch.zeros(M, dtype=torch.float32, device=device)
                for _ in range(n_iters):
                    log_u = log_r - torch.logsumexp(L_pad + log_v[None, :], dim=1)
                    log_v = -torch.logsumexp(L_pad + log_u[:, None], dim=0)
                P = torch.exp(L_pad[:N] + log_u[:N, None] + log_v[None, :])
                P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)
                return P.cpu().numpy().astype(np.float32)
    L = (ll / max(float(temp), 1e-6)).astype(np.float64)
    N, M = L.shape
    if M == N:
        L = L - L.max(axis=1, keepdims=True)
        log_u = np.zeros(N, dtype=np.float64)
        log_v = np.zeros(M, dtype=np.float64)
        for _ in range(n_iters):
            m_r = (L + log_v[None, :]).max(axis=1)
            log_u = -(m_r + np.log(np.exp(L + log_v[None, :] - m_r[:, None]).sum(axis=1)))
            m_c = (L + log_u[:, None]).max(axis=0)
            log_v = -(m_c + np.log(np.exp(L + log_u[:, None] - m_c[None, :]).sum(axis=0)))
        P = np.exp(L + log_u[:, None] + log_v[None, :])
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
        return P.astype(np.float32)
    else:
        assert M > N, "Rectangular Sinkhorn requires M >= N"
        L_pad = np.vstack([L - L.max(axis=1, keepdims=True), np.zeros((1, M), dtype=np.float64)])
        log_r = np.zeros(N + 1, dtype=np.float64)
        log_r[-1] = np.log(float(M - N))
        log_u = np.zeros(N + 1, dtype=np.float64)
        log_v = np.zeros(M, dtype=np.float64)
        for _ in range(n_iters):
            m_r = (L_pad + log_v[None, :]).max(axis=1)
            log_u = log_r - (m_r + np.log(np.exp(L_pad + log_v[None, :] - m_r[:, None]).sum(axis=1)))
            m_c = (L_pad + log_u[:, None]).max(axis=0)
            log_v = -(m_c + np.log(np.exp(L_pad + log_u[:, None] - m_c[None, :]).sum(axis=0)))
        P = np.exp(L_pad[:N] + log_u[:N, None] + log_v[None, :])
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
        return P.astype(np.float32)


def mbr_select(P: np.ndarray, O_mat: np.ndarray, device: str = "cuda:0") -> np.ndarray:
    """Discrete Minimum Bayes Risk selection: argmax_j sum_i P[r, i] * O_mat[j, i]."""
    with torch.inference_mode():
        Pt = torch.as_tensor(P, dtype=torch.float32, device=device)
        Ot = torch.as_tensor(O_mat, dtype=torch.float32, device=device)
        # Expected OCF (N, M_cand) = Pt @ Ot.T
        exp_ocf = Pt @ Ot.T
        return exp_ocf.argmax(dim=1).cpu().numpy()


# --- from prod_common.py
def preprocess_train_and_test_same_session(
    ev_tr_raw_4d: np.ndarray,
    pre_tr_raw_4d: np.ndarray,
    ev_te_raw_4d: np.ndarray,
    pre_te_raw_4d: np.ndarray,
    zscore_test_by_train: bool = True,
    n_pop_pcs: int = 8,
    ridge: float = 300.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Leak-free same-session z-score + causal [0-35ms] pre-evoked conditioning.

    ev_tr_raw_4d: (N_c, R_tr, U, B)
    ev_te_raw_4d: (N_te, K_te, U, B)
    """
    U, B = ev_tr_raw_4d.shape[-2], ev_tr_raw_4d.shape[-1]
    tr_z, mu, sd = zscore_session(ev_tr_raw_4d)
    p_tr_z, p_mu, p_sd = zscore_session(pre_tr_raw_4d)
    if zscore_test_by_train:
        te_z = ((ev_te_raw_4d - mu) / sd).astype(np.float32)
        p_te_z = ((pre_te_raw_4d - p_mu) / p_sd).astype(np.float32)
    else:
        te_z, _, _ = zscore_session(ev_te_raw_4d)
        p_te_z, _, _ = zscore_session(pre_te_raw_4d)

    res = (tr_z - tr_z.mean(axis=1, keepdims=True)).reshape(-1, U, B)
    p_tr_flat = p_tr_z.reshape(-1, U, 2)
    tr_dn = fit_apply_causal_pre_cond(res, p_tr_flat, tr_z.reshape(-1, U, B), p_tr_flat, n_pop_pcs=n_pop_pcs, ridge=ridge).reshape(tr_z.shape)
    te_dn = fit_apply_causal_pre_cond(res, p_tr_flat, te_z.reshape(-1, U, B), p_te_z.reshape(-1, U, 2), n_pop_pcs=n_pop_pcs, ridge=ridge).reshape(te_z.shape)

    tr_out, mu_c, sd_c = zscore_session(tr_dn)
    if zscore_test_by_train:
        te_out = ((te_dn - mu_c) / sd_c).astype(np.float32)
    else:
        te_out, _, _ = zscore_session(te_dn)
    return tr_out, te_out


# --- from neural_decoder.py
def extract_fine_spike_tensors(d: dict, n_units: int, sr: int = 30000) -> Tuple[np.ndarray, np.ndarray]:
    """Extract per-trial (1) 24 x 10ms counts across [10..250ms] and (2) [inv_latency, burst_count] per unit."""
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    t_ms = d["spike_samples"].astype(np.float32) * (1000.0 / sr)
    u_idx = d["unit_index"].astype(np.int64)

    # 1) 24 bins of 10ms from 10ms to 250ms
    edges = np.linspace(10.0, 250.0, 25)
    b_idx = np.searchsorted(edges, t_ms, side="right") - 1
    valid = (b_idx >= 0) & (b_idx < 24)
    flat = (trial_idx[valid] * n_units + u_idx[valid]) * 24 + b_idx[valid]
    bins24 = np.bincount(flat, minlength=n_trials * n_units * 24).reshape(n_trials, n_units, 24).astype(np.float32)
    bins24 = np.sqrt(bins24 + 0.375)

    # 2) First-spike inverse-latency in [35, 250]ms & ISI <= 10ms burst count
    m = (t_ms >= 35.0) & (t_ms < 250.0)
    tr, ui, tm = trial_idx[m], u_idx[m], t_ms[m]
    key = tr * n_units + ui
    order = np.lexsort((tm, key))
    key_s, tm_s = key[order], tm[order]

    inv_lat = np.zeros(n_trials * n_units, dtype=np.float32)
    burst_cnt = np.zeros(n_trials * n_units, dtype=np.float32)
    if len(key_s) > 0:
        first_m = np.empty(len(key_s), dtype=bool)
        first_m[0] = True
        first_m[1:] = key_s[1:] != key_s[:-1]
        inv_lat[key_s[first_m]] = np.exp(-(tm_s[first_m] - 35.0) / 40.0)

        same = key_s[1:] == key_s[:-1]
        is_b = same & ((tm_s[1:] - tm_s[:-1]) <= 10.0)
        if is_b.any():
            burst_cnt = np.bincount(key_s[1:][is_b], minlength=n_trials * n_units).astype(np.float32)

    aux = np.stack([inv_lat.reshape(n_trials, n_units), np.sqrt(burst_cnt.reshape(n_trials, n_units) + 0.375)], axis=-1)
    return bins24, aux.astype(np.float32)


# --- from v1_pyramid_se.py
class SEBlock2D(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, mid),
            nn.ELU(inplace=True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x)[:, :, None, None]
        return x * w


class SEResBlock2D(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
            nn.ELU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
            SEBlock2D(ch, reduction=4),
        )
        self.act = nn.ELU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


# --- from exp_r6_track3a_dwhite_gated.py
class SwiGLUBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(self.norm(x)).chunk(2, dim=-1)
        return x + self.w3(self.drop(F.silu(a) * b))


# --- from v6_cross_mouse.py
class DifferentiableGaborDoG(nn.Module):
    """Exact differentiable separable GPU front-end: 1 lum + 8 oriented Gabor (2 scales) + optional 4 DoG ON/OFF (13-ch)."""

    def __init__(self, gabor_scales: int = 2, use_dog: bool = True):
        super().__init__()
        self.gabor_scales = gabor_scales
        self.use_dog = use_dog
        self.out_ch = 1 + 4 * gabor_scales + (4 if use_dog else 0)

        kxx = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32)[None, None]
        kyy = kxx.transpose(-1, -2).contiguous()
        kxy = torch.tensor([[0.25, 0, -0.25], [0, 0, 0], [-0.25, 0, 0.25]], dtype=torch.float32)[None, None]
        self.register_buffer("k_deriv", torch.cat([kxx, kyy, kxy], dim=0))

        sigmas = (1.5,) if gabor_scales == 1 else (1.2, 2.8)
        self.sigmas = sigmas
        self.rads = []
        for idx, sig in enumerate(sigmas):
            rad = int(math.ceil(3.0 * sig))
            self.rads.append(rad)
            g1 = self._make_g1(sig, rad)
            self.register_buffer(f"g1_y_{idx}", g1[None, None, :, None].contiguous())
            self.register_buffer(f"g1_x_{idx}", g1[None, None, None, :].contiguous())

        oris = []
        for deg in (0.0, 45.0, 90.0, 135.0):
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            oris.append([c * c, s * s, 2.0 * s * c])
        self.register_buffer("ori_w", torch.tensor(oris, dtype=torch.float32))

        if use_dog:
            # Fine retinal/LGN DoG (0.8 vs 2.0) and coarse DoG (1.8 vs 4.5)
            self.dog_pairs = [(0.8, 2.0, 4.0), (1.8, 4.5, 4.0)]
            self.dog_rads = []
            for idx, (s1, s2, _) in enumerate(self.dog_pairs):
                r1, r2 = int(math.ceil(3.0 * s1)), int(math.ceil(3.0 * s2))
                self.dog_rads.append((r1, r2))
                g_a = self._make_g1(s1, r1)
                g_b = self._make_g1(s2, r2)
                self.register_buffer(f"dg_ay_{idx}", g_a[None, None, :, None].contiguous())
                self.register_buffer(f"dg_ax_{idx}", g_a[None, None, None, :].contiguous())
                self.register_buffer(f"dg_by_{idx}", g_b[None, None, :, None].contiguous())
                self.register_buffer(f"dg_bx_{idx}", g_b[None, None, None, :].contiguous())

    @staticmethod
    def _make_g1(sig: float, rad: int) -> torch.Tensor:
        coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
        g1 = torch.exp(-0.5 * (coords / sig) ** 2)
        return g1 / g1.sum()

    def forward(self, x_lum: torch.Tensor) -> torch.Tensor:
        chans = [x_lum]
        for idx, (sig, rad) in enumerate(zip(self.sigmas, self.rads)):
            gy = getattr(self, f"g1_y_{idx}")
            gx = getattr(self, f"g1_x_{idx}")
            xs = F.conv2d(F.conv2d(x_lum, gy, padding=(rad, 0)), gx, padding=(0, rad))
            d3 = F.conv2d(xs, self.k_deriv, padding=1)
            d_phi = torch.einsum("oc,bchw->bohw", self.ori_w, d3)
            scale_gain = 3.0 if sig <= 1.8 else 6.0
            chans.append(torch.sqrt(d_phi.square() + 1e-4) * scale_gain)
        if self.use_dog:
            for idx, ((_, _, gain), (r1, r2)) in enumerate(zip(self.dog_pairs, self.dog_rads)):
                a = F.conv2d(F.conv2d(x_lum, getattr(self, f"dg_ay_{idx}"), padding=(r1, 0)), getattr(self, f"dg_ax_{idx}"), padding=(0, r1))
                b = F.conv2d(F.conv2d(x_lum, getattr(self, f"dg_by_{idx}"), padding=(r2, 0)), getattr(self, f"dg_bx_{idx}"), padding=(0, r2))
                dog = (a - b) * gain
                chans.append(F.relu(dog))
                chans.append(F.relu(-dog))
        return torch.cat(chans, dim=1)


# --- from stn_v5.py
def warp_raw_bicubic(raw_1ch: torch.Tensor, dy_px: torch.Tensor, dx_px: torch.Tensor) -> torch.Tensor:
    """Differentiable sub-pixel 2-DOF bicubic warp on raw (B, 1, 64, 64) images matching shift_image_batch sign!

    Convention: out[y, x] = raw_1ch[y - dy_px, x - dx_px] (positive dy DOWN, positive dx RIGHT).
    Preserves ~100% sharp edge contrast at half-pixel shifts and matches integer shift_image_batch to <3e-6!
    """
    B, _, H, _ = raw_1ch.shape
    sf = 2.0 / float(H - 1)
    tx = -dx_px * sf
    ty = -dy_px * sf
    one = torch.ones_like(tx)
    zero = torch.zeros_like(tx)
    if tx.ndim == 0:
        row0 = torch.stack([one, zero, tx])
        row1 = torch.stack([zero, one, ty])
        theta = torch.stack([row0, row1], dim=0)[None].expand(B, 2, 3)
    else:
        row0 = torch.stack([one, zero, tx], dim=-1)
        row1 = torch.stack([zero, one, ty], dim=-1)
        theta = torch.stack([row0, row1], dim=1)
    grid = F.affine_grid(theta, raw_1ch.size(), align_corners=True)
    return F.grid_sample(raw_1ch, grid, mode="bicubic", padding_mode="zeros", align_corners=True)


# --- from prod_task3_v5_p1.py
GRID_9_1PX = [(float(oy), float(ox)) for oy in (-1, 0, 1) for ox in (-1, 0, 1)]


# --- from exp_r9_neuroclip_poc.py
def fit_unit_spatial_whitener(Y_tr_list: List[np.ndarray], alpha: float = 0.45) -> np.ndarray:
    """Fit (U, U) symmetric noise whitener strictly on training repeat residuals across all time bins."""
    # Y_tr_list[s]: (N, R, U, B)
    res_l = []
    for Y in Y_tr_list:
        r = (Y - Y.mean(axis=1, keepdims=True))  # (N, R, U, B)
        # Transpose to (N, R, B, U) -> (-1, U)
        res_l.append(r.transpose(0, 1, 3, 2).reshape(-1, Y.shape[2]))
    R_all = np.concatenate(res_l, axis=0).astype(np.float64)
    S = (R_all.T @ R_all) / max(len(R_all), 1)
    S_reg = (1.0 - alpha) * S + alpha * np.diag(np.diag(S)) + 1e-4 * np.eye(S.shape[0])
    ev, vec = np.linalg.eigh(S_reg)
    ev = np.maximum(ev, 1e-4)
    W_u = (vec / np.sqrt(ev)[None, :]) @ vec.T
    return W_u.astype(np.float32)


def make_dual_channel_neural(Y: np.ndarray, W_u: np.ndarray) -> np.ndarray:
    """Build (N, R, 2, U, B) tensor: ch0 = causally-denoised z-scored, ch1 = unit-whitened."""
    # Y: (N, R, U, B)
    Yw = np.einsum("nrub,uk->nrkb", Y, W_u).astype(np.float32)
    return np.stack([Y.astype(np.float32), Yw], axis=2)


class TemporalAttnBlock(nn.Module):
    """Lightweight Pre-Norm Multi-Head Temporal Self-Attention + SwiGLU FFN over T=12 time bins."""

    def __init__(self, dim: int = 256, n_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.ffn = SwiGLUBlock(dim, dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, dim)
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        return self.ffn(x)


class NeuroCLIPNet(nn.Module):
    """End-to-End Spatiotemporal Neural-to-Visual Contrastive Network (`256-dim` L2-normalized joint space)."""

    def __init__(
        self,
        n_units: int,
        n_bins: int,
        n_sessions: int,
        in_ch_vis: int = 13,
        emb_dim: int = 256,
        d_model: int = 256,
        unit_drop: float = 0.15,
        noise_std: float = 0.20,
    ):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.n_sessions = n_sessions
        self.in_ch_vis = in_ch_vis
        self.emb_dim = emb_dim
        self.unit_drop = unit_drop
        self.noise_std = noise_std

        # Per-session FiLM on neural inputs (strongly pulled toward identity, dropped 35% of steps!)
        self.sess_scale = nn.Parameter(torch.ones(n_sessions, 2, n_units, 1))
        self.sess_shift = nn.Parameter(torch.zeros(n_sessions, 2, n_units, 1))

        # --- Neural Tower ---
        # Factorized per-unit multi-scale 1D temporal stem (preserves single-unit onset/sustained dynamics!)
        self.dw_t3 = nn.Conv1d(2 * n_units, 2 * n_units, kernel_size=3, padding=1, groups=2 * n_units, bias=False)
        self.dw_t5 = nn.Conv1d(2 * n_units, 2 * n_units, kernel_size=5, padding=2, groups=2 * n_units, bias=False)
        self.t_proj = nn.Sequential(
            nn.Conv1d(4 * n_units, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.pos_t = nn.Parameter(torch.randn(1, n_bins, d_model) * 0.02)
        self.t_blocks = nn.Sequential(
            TemporalAttnBlock(d_model, n_heads=4, dropout=0.20),
            TemporalAttnBlock(d_model, n_heads=4, dropout=0.20),
        )
        # 4 learned temporal queries pooling over T=12 bins
        self.t_q = nn.Conv1d(d_model, 4, kernel_size=1)

        # Direct cross-neuron gated summary branch (from time-averaged + early/mid/late 3-band summary + aux!)
        self.aux_mlp = nn.Sequential(
            nn.Linear(2 * n_units, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.n_head = nn.Sequential(
            nn.Linear(4 * d_model + 128, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.20),
            SwiGLUBlock(384, 384, dropout=0.20),
            nn.LayerNorm(384),
            nn.Linear(384, emb_dim),
        )

        # --- Visual Tower (Multi-Scale GaborDoG + SE-ResNet + Retinotopic Spatial Pyramid 4x4 + 2x2 + 1x1!) ---
        self.v_core = nn.Sequential(
            nn.Conv2d(in_ch_vis, 32, 5, stride=2, padding=2, bias=False),  # 32x32
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            SEResBlock2D(32, dilation=1),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),         # 16x16
            nn.BatchNorm2d(64),
            nn.ELU(inplace=True),
            SEResBlock2D(64, dilation=1),
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),         # 8x8
            nn.BatchNorm2d(96),
            nn.ELU(inplace=True),
            SEResBlock2D(96, dilation=1),
            SEResBlock2D(96, dilation=2),
        )
        # Retinotopic spatial pyramid: 4x4 (16) + 2x2 (4) + 1x1 (1) = 21 cells * 96 = 2016
        self.v_head = nn.Sequential(
            nn.Linear(96 * 21, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            SwiGLUBlock(384, 384, dropout=0.15),
            nn.LayerNorm(384),
            nn.Linear(384, emb_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def encode_neural(
        self,
        x_2ub: torch.Tensor,
        aux_u2: torch.Tensor,
        sess_idx: Optional[int] = None,
        apply_aug: bool = True,
    ) -> torch.Tensor:
        # x_2ub: (B, 2, U, T), aux_u2: (B, U, 2)
        B = x_2ub.shape[0]
        if sess_idx is not None:
            x_2ub = x_2ub * self.sess_scale[sess_idx][None] + self.sess_shift[sess_idx][None]
            aux_u2 = aux_u2 * self.sess_scale[sess_idx, 0][None] + self.sess_shift[sess_idx, 0][None]
        if self.training and apply_aug:
            if self.unit_drop > 0.0:
                keep = (torch.rand(B, 1, self.n_units, 1, device=x_2ub.device) >= self.unit_drop).float() / (1.0 - self.unit_drop)
                x_2ub = x_2ub * keep
                aux_u2 = aux_u2 * keep[:, 0]
            if self.noise_std > 0.0:
                x_2ub = x_2ub + self.noise_std * torch.randn_like(x_2ub)
            # Random 1-bin temporal masking
            if torch.rand(1).item() < 0.35:
                t_drop = torch.randint(0, self.n_bins, (B,), device=x_2ub.device)
                t_mask = torch.ones((B, 1, 1, self.n_bins), device=x_2ub.device)
                t_mask[torch.arange(B, device=x_2ub.device), :, :, t_drop] = 0.0
                x_2ub = x_2ub * t_mask

        xf = x_2ub.reshape(B, 2 * self.n_units, self.n_bins)
        h_t = torch.cat([self.dw_t3(xf), self.dw_t5(xf)], dim=1)  # (B, 4U, T)
        h = self.t_proj(h_t).transpose(1, 2) + self.pos_t          # (B, T, D)
        h = self.t_blocks(h).transpose(1, 2)                       # (B, D, T)
        w = torch.softmax(self.t_q(h), dim=-1)                     # (B, 4, T)
        pooled = torch.einsum("bdt,bqt->bqd", h, w).flatten(1)     # (B, 4D)
        ha = self.aux_mlp(aux_u2.flatten(1))
        z = self.n_head(torch.cat([pooled, ha], dim=1))
        return F.normalize(z, dim=-1)

    def encode_visual(self, x_dog: torch.Tensor) -> torch.Tensor:
        f = self.v_core(x_dog)  # (B, 96, 8, 8)
        p4 = F.adaptive_avg_pool2d(f, (4, 4)).flatten(1)
        p2 = F.adaptive_avg_pool2d(f, (2, 2)).flatten(1)
        p1 = F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
        return F.normalize(self.v_head(torch.cat([p4, p2, p1], dim=1)), dim=-1)

    def reg_loss(self) -> torch.Tensor:
        return 2.0 * ((self.sess_scale - 1.0).square().mean() + self.sess_shift.square().mean())


def train_neuroclip(
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    X_tr_list: List[np.ndarray],   # list of S x (N, R, 2, U, B)
    Aux_tr_list: List[np.ndarray], # list of S x (N, R, U, 2)
    sess_shifts: np.ndarray,       # (S, 2)
    O_dir: np.ndarray,
    ocf_beta: float = 0.30,
    tau_ocf: float = 7.5,
    n2n_weight: float = 0.15,
    sess_drop_prob: float = 0.35,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 2.0e-3,
    seed: int = 42,
    device: str = "cuda:0",
    log=None,  # added: per-epoch loss callback
    shift_lr: float = 0.0,  # added: > 0 also learns the per-session image shifts
    extra: Optional[Tuple[np.ndarray, np.ndarray]] = None,  # added: (X, Aux) of extra classes with more repeats, (S, M, K, ...); raw_1ch and O_dir include them last
) -> NeuroCLIPNet:
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(X_tr_list)
    N, R, _, U, B_bins = X_tr_list[0].shape

    model = NeuroCLIPNet(n_units=U, n_bins=B_bins, n_sessions=S, in_ch_vis=fe_dog.out_ch, emb_dim=256, d_model=256).to(device)
    raw_t = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    X_t = torch.stack([torch.as_tensor(x, dtype=torch.float32, device=device) for x in X_tr_list], dim=0)
    A_t = torch.stack([torch.as_tensor(a, dtype=torch.float32, device=device) for a in Aux_tr_list], dim=0)
    N_base = N
    if extra is not None:  # added: extra classes get R freshly drawn trials per session every epoch
        E_x, E_a = [torch.as_tensor(q, dtype=torch.float16) for q in extra]
        M_x, K_x = E_x.shape[1:3]
        X_t = torch.cat([X_t, X_t.new_zeros((S, M_x) + tuple(X_t.shape[2:]))], dim=1)
        A_t = torch.cat([A_t, A_t.new_zeros((S, M_x) + tuple(A_t.shape[2:]))], dim=1)
        N = N + M_x
    O_t = torch.as_tensor(O_dir, dtype=torch.float32, device=device)
    sh_t = torch.as_tensor(sess_shifts[:, :2], dtype=torch.float32, device=device).clone().requires_grad_(shift_lr > 0)
    sh_opt = torch.optim.Adam([sh_t], lr=shift_lr) if shift_lr > 0 else None

    steps_per_ep = max(1, (N + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos")
    ema_p = None
    ema_start = int(epochs * 0.55)
    rng = np.random.default_rng(seed + 1777)

    model.train()
    for ep in range(epochs):
        if extra is not None:
            pick = torch.as_tensor(np.argsort(rng.random((S, M_x, K_x)), axis=2)[:, :, :R])
            g_s, g_m = torch.arange(S)[:, None, None], torch.arange(M_x)[None, :, None]
            X_t[:, N_base:] = E_x[g_s, g_m, pick].float().to(device)
            A_t[:, N_base:] = E_a[g_s, g_m, pick].float().to(device)
        perm = torch.randperm(N, device=device)
        for st in range(0, N, batch_size):
            idx = perm[st : st + batch_size]
            bs = len(idx)
            if bs < 16:
                continue
            rb = raw_t[idx]
            O_b = O_t[idx][:, idx]
            eye_b = torch.eye(bs, dtype=torch.float32, device=device)
            tgt_n2v = (1.0 - ocf_beta) * eye_b + ocf_beta * torch.softmax(O_b / float(tau_ocf), dim=1)
            tgt_v2n = (1.0 - ocf_beta) * eye_b + ocf_beta * torch.softmax(O_b.T / float(tau_ocf), dim=1)

            opt.zero_grad(set_to_none=True)
            if sh_opt is not None:
                sh_opt.zero_grad(set_to_none=True)
                sh_opt.param_groups[0]['lr'] = shift_lr * max(0.0, 1.0 - ep / (0.5 * epochs))  # frozen in the second half
            loss_tot = 0.0
            scale = model.logit_scale.exp().clamp(max=50.0)
            for s in range(S):
                jy = torch.randint(-1, 2, (bs,), device=device).float()
                jx = torch.randint(-1, 2, (bs,), device=device).float()
                xb_v = fe_dog(warp_raw_bicubic(rb, sh_t[s, 0] + jy, sh_t[s, 1] + jx))

                r1 = torch.randint(0, R, (bs,), device=device)
                r2 = (r1 + torch.randint(1, R, (bs,), device=device)) % R
                xn1 = X_t[s, idx, r1]
                an1 = A_t[s, idx, r1]
                # 25% of steps average 2 repeats so tower is also calibrated for multi-repeat T2!
                if rng.random() < 0.25:
                    xn1 = 0.5 * (xn1 + X_t[s, idx, r2])
                    an1 = 0.5 * (an1 + A_t[s, idx, r2])
                s_use = None if (rng.random() < sess_drop_prob) else s

                with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                    zv = model.encode_visual(xb_v)
                    zn1 = model.encode_neural(xn1, an1, sess_idx=s_use)
                logits = scale * (zn1.float() @ zv.float().T)
                l_n2v = -(tgt_n2v * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                l_v2n = -(tgt_v2n * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
                l_s = 0.5 * (l_n2v + l_v2n)

                if n2n_weight > 0.0 and R >= 2:
                    xn2 = X_t[s, idx, r2]
                    an2 = A_t[s, idx, r2]
                    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                        zn2 = model.encode_neural(xn2, an2, sess_idx=s_use)
                    l_nn = scale * (zn1.float() @ zn2.float().T)
                    l_cons = 0.5 * (
                        -(tgt_n2v * F.log_softmax(l_nn, dim=1)).sum(dim=1).mean()
                        - (tgt_v2n * F.log_softmax(l_nn.T, dim=1)).sum(dim=1).mean()
                    )
                    l_s = l_s + n2n_weight * l_cons
                loss_tot = loss_tot + l_s / float(S)

            loss = loss_tot + model.reg_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if sh_opt is not None:
                sh_opt.step()
            sched.step()
            ep_loss = loss.detach() if st == 0 else ep_loss + loss.detach()
            if ep >= ema_start:
                with torch.no_grad():
                    if ema_p is None:
                        ema_p = [p.detach().clone() for p in model.parameters()]
                    else:
                        for e_p, p in zip(ema_p, model.parameters()):
                            e_p.mul_(0.992).add_(p.detach(), alpha=0.008)

        if log is not None:
            log(ep, float(ep_loss) / steps_per_ep, sh_t.detach().cpu().numpy())

    if ema_p is not None:
        with torch.no_grad():
            for p, e_p in zip(model.parameters(), ema_p):
                p.copy_(e_p)
            # Clean BN refresh (apply_aug=False so BN tracks clean uncorrupted feature stats across repeats & sess modes)
            model.train()
            for mod in model.modules():
                if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    mod.reset_running_stats()
                    mod.momentum = None
            for s in range(S):
                for st in range(0, N, 256):
                    rb = raw_t[st : st + 256]
                    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                        _ = model.encode_visual(fe_dog(warp_raw_bicubic(rb, sh_t[s, 0], sh_t[s, 1])))
                        for r_i in range(R):
                            _ = model.encode_neural(X_t[s, st : st + 256, r_i], A_t[s, st : st + 256, r_i], sess_idx=s, apply_aug=False)
                        _ = model.encode_neural(X_t[s, st : st + 256, 0], A_t[s, st : st + 256, 0], sess_idx=None, apply_aug=False)
    model.eval()
    model.learned_shifts = sh_t.detach().cpu().numpy()
    del raw_t, X_t, A_t, O_t
    return model


@torch.inference_mode()
def extract_neuroclip_embs_tta(
    models: List[NeuroCLIPNet],
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    X_eval: np.ndarray,    # (N, R, 2, U, B)
    Aux_eval: np.ndarray,  # (N, R, U, 2)
    dy: float,
    dx: float,
    sess_idx: Optional[int] = None,
    tta: bool = True,
    device: str = "cuda:0",
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], np.ndarray]:
    """Return per-seed (zv_list, zn_list, scales) + ensemble LL `(N, N)` (both per-rep mean AND emb-mean)."""
    N, R = X_eval.shape[:2]
    shifts = GRID_9_1PX if tta else [(0.0, 0.0)]
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    X_g = torch.as_tensor(X_eval, dtype=torch.float32, device=device)
    A_g = torch.as_tensor(Aux_eval, dtype=torch.float32, device=device)

    zv_list, zn_list, sc_list = [], [], []
    ll_acc = np.zeros((N, len(raw_1ch)), dtype=np.float32)

    for m in models:
        m.eval()
        # 9-shift TTA visual embeddings
        zv_sum = torch.zeros((len(raw_1ch), m.emb_dim), dtype=torch.float32, device=device)
        for oy, ox in shifts:
            dy_t = torch.tensor(float(dy + oy), dtype=torch.float32, device=device)
            dx_t = torch.tensor(float(dx + ox), dtype=torch.float32, device=device)
            for st in range(0, len(raw_1ch), 256):
                rb = raw_gpu[st : st + 256]
                with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                    zv_b = m.encode_visual(fe_dog(warp_raw_bicubic(rb, dy_t, dx_t)))
                zv_sum[st : st + 256] += zv_b.float()
        zv = F.normalize(zv_sum, dim=-1)

        # Neural embeddings averaged across repeats (and per-repeat L2 normalized)
        zn_sum = torch.zeros((N, m.emb_dim), dtype=torch.float32, device=device)
        sc = float(m.logit_scale.exp().clamp(max=50.0).item())
        for r in range(R):
            for st in range(0, N, 256):
                with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                    zn_b = m.encode_neural(X_g[st : st + 256, r], A_g[st : st + 256, r], sess_idx=sess_idx)
                zn_sum[st : st + 256] += zn_b.float() / float(R)
        zn = F.normalize(zn_sum, dim=-1)
        ll_m = (sc * (zn @ zv.T)).cpu().numpy().astype(np.float32)
        ll_acc += ll_m / float(len(models))
        zv_list.append(zv.cpu().numpy().astype(np.float32))
        zn_list.append(zn.cpu().numpy().astype(np.float32))
        sc_list.append(sc)

    del raw_gpu, X_g, A_g
    return zv_list, zn_list, sc_list, ll_acc
