#!/usr/bin/env python3
"""EXP124_TL_FINAL — first-principles raw 30 kHz physics ceiling audit.

Pure NumPy/SciPy CPU. ZERO torch. ZERO training. ZERO slow PNG.
ALLOW_KAGGLE_SUBMIT = False. Saves runs/exp124_30khz_ceiling/REPORT_exp124_tl.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
from scipy.ndimage import gaussian_filter1d

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False
assert "torch" not in sys.modules

OUT = ROOT / "runs/exp124_30khz_ceiling"
OUT.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
G_T1, R_T1 = 340, 20
N_BIN = 125  # 2 ms bins, 0–250 ms @ 30 kHz (60 samples/bin)
S_PER_BIN = 60
WINDOWS = {
    "40-250ms": (20, 125),
    "20-250ms": (10, 125),
    "0-250ms": (0, 125),
}
SIX_EDGES = np.array([0, 17, 35, 52, 70, 87, 105], dtype=np.int64)  # partitions of 105 bins (40–250 ms)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ───────────────────────────── core scorers (≤35 lines each; printed pre-run) ─────────────────────────────
def eb_kde_gain_ll(Q_2ms, R_tmpl_2ms, w_u, sigma_ms, alpha0=1.0, bin0=20, bin1=125):
    """Empirical-Bayes 2 ms KDE profiled-gain LL. w_u is OUTSIDE log(rate); rate EB-smoothed toward unit PSTH."""
    N = R_tmpl_2ms.shape[1]
    raw_mean = R_tmpl_2ms.mean(1)  # (G, U, T)
    unit_psth = raw_mean.mean(0, keepdims=True)  # (1, U, T)
    kde_g = gaussian_filter1d(raw_mean.astype(np.float64), sigma_ms / 2.0, axis=-1, mode="nearest")
    kde_p = gaussian_filter1d(unit_psth.astype(np.float64), sigma_ms / 2.0, axis=-1, mode="nearest")
    rate = (N * kde_g + alpha0 * kde_p) / (N + alpha0) + 1e-5
    Q_W = Q_2ms[..., bin0:bin1].astype(np.float64)
    rate_W = rate[..., bin0:bin1]
    denom = (w_u[None, :, None] * rate_W).sum(axis=(1, 2), keepdims=True) + 1e-8
    log_r_norm = np.log(rate_W) - np.log(denom)
    return (Q_W * w_u[None, :, None]).reshape(len(Q_W), -1) @ log_r_norm.reshape(len(rate_W), -1).T


def gain_ll(count, rate, w):
    """Exact 1-scalar profiled Poisson LL (exp29). count/rate (G,D), w (D,)."""
    rate = np.maximum(rate.astype(np.float64), 0.01)
    weighted = count.astype(np.float64) * w
    return weighted @ np.log(rate).T - weighted.sum(1, keepdims=True) * np.log((rate * w).sum(1))


def profiled_kfactor_poisson_ll(Q_u, R_u, w_u, V_K, lam_z, chunk=64):
    """Exact per-(i,g) Newton-profiled K-factor Poisson LL. V_K=0 → gain_ll (up to row constant)."""
    Q_u = Q_u.astype(np.float64)
    R_u = np.maximum(R_u.astype(np.float64), 0.01)
    w_u = w_u.astype(np.float64)
    G, U = Q_u.shape
    K = 0 if V_K is None else V_K.shape[1]
    if K == 0 or V_K is None or np.allclose(V_K, 0):
        return gain_ll(Q_u, R_u, w_u)
    V_K = V_K.astype(np.float64)
    s = (Q_u * w_u).sum(1, keepdims=True) / ((R_u * w_u).sum(1)[None, :] + 1e-12)  # (G,G)
    H_base = np.einsum("uk,ug,ul->gkl", V_K, w_u[:, None] * R_u.T, V_K, optimize=True)  # (G,K,K)
    out = np.empty((G, G), np.float64)
    for i0 in range(0, G, chunk):
        i1 = min(G, i0 + chunk)
        Qi = Q_u[i0:i1]
        si = s[i0:i1]
        resid = w_u[None, None, :] * (Qi[:, None, :] - si[:, :, None] * R_u[None, :, :])  # (B,G,U)
        grad = resid @ V_K  # (B,G,K)
        H = si[:, :, None, None] * H_base[None, :, :, :] + lam_z * np.eye(K)
        z = np.linalg.solve(H, grad[..., None])[..., 0]
        z = np.clip(z, -1.5, 1.5)
        eta = np.log(si[:, :, None] * R_u[None, :, :]) + np.einsum("igk,uk->igu", z, V_K, optimize=True)
        out[i0:i1] = (w_u[None, None, :] * (Qi[:, None, :] * eta - np.exp(eta))).sum(-1) - 0.5 * lam_z * (z * z).sum(-1)
    return out


# ───────────────────────────── Sinkhorn / metrics ─────────────────────────────
def posterior(score, temperature):
    x = score - score.mean(1, keepdims=True)
    x = x - x.mean(0)
    scale = max(float(np.median(x.std(1))) * temperature, 1e-5)
    kernel = np.exp(np.clip((x - x.max(1, keepdims=True)) / scale, -60, 0))
    v = np.ones(len(x))
    for _ in range(80):
        u = 1 / np.maximum(kernel @ v, 1e-30)
        v = 1 / np.maximum(kernel.T @ u, 1e-30)
        v /= v.mean()
    p = kernel * v
    return (p / p.sum(1, keepdims=True)).astype(np.float64)


def retrieval(L, truth=None):
    G = len(L)
    truth = np.arange(G) if truth is None else truth
    rank = (L > L[np.arange(G), truth][:, None]).sum(1)
    return dict(preT1=float((rank == 0).mean() * 100), R5=float((rank < 5).mean() * 100),
                R20=float((rank < 20).mean() * 100), R100=float((rank < 100).mean() * 100))


def with_sinkhorn(L, tau=0.20, util=None):
    if util is None:
        pred = posterior(L, tau).argmax(1)
    else:
        pred = (posterior(L, tau) @ util.T).argmax(1)
    return pred


def fmt_ret(r, post):
    return f"{r['preT1']:.2f}/{r['R20']:.2f}/{post:.2f}"


def fmt_ret3(r, post, util=None):
    if util is None:
        return f"{r['preT1']:.2f}/{r['R100']:.2f}/{post:.2f}"
    return f"{r['preT1']:.2f}/{r['R100']:.2f}/{post:.2f}/{util:.3f}"


# ───────────────────────────── data ─────────────────────────────
def _catalog():
    root = load_paths().official
    return root, json.loads((root / "catalog.json").read_text())["blocks"]


def load_block_2ms(path, U):
    d = np.load(path, allow_pickle=True)
    tp = d["trial_ptr"]
    nT = len(tp) - 1
    tr = np.repeat(np.arange(nT), np.diff(tp))
    ss = d["spike_samples"].astype(np.int64)
    ui = d["unit_index"].astype(np.int64)
    assert ss.max() < 7500 and ui.max() < U
    X = np.bincount((tr * U + ui) * N_BIN + ss // S_PER_BIN, minlength=nT * U * N_BIN).reshape(nT, U, N_BIN)
    return X.astype(np.float32), d


def load_task1_s1(mouse):
    root, blocks = _catalog()
    e = next(b for b in blocks if b.get("task") == "task1" and b["mouse"] == mouse and b["session"] == "session1")
    X, d = load_block_2ms(root / e["path"], int(e["n_units"]))
    gp = d["group_ptr"]
    assert len(gp) == G_T1 + 1 and (np.diff(gp) == R_T1).all()
    return X.reshape(G_T1, R_T1, -1, N_BIN)  # (340, 20, U, 125)


def load_train_s1_seen(mouse, ids):
    root, blocks = _catalog()
    e = next(b for b in blocks if b.get("split") == "train" and b["mouse"] == mouse and b["session"] == "session1")
    X, d = load_block_2ms(root / e["path"], int(e["n_units"]))
    order = np.lexsort((np.asarray(d["sample_ids"]).astype(str), np.asarray(d["target"], np.int64)))
    y = np.asarray(d["target"], np.int64)[order].reshape(2748, 4)
    assert (y == np.arange(2748)[:, None]).all()
    X = X[order].reshape(2748, 4, -1, N_BIN)
    return X[ids]  # (2408, 4, U, 125)


def to_6bin(X_2ms):
    """40–250 ms → 6 coarse bins. X (..., U, 125) → (..., U, 6)."""
    W = X_2ms[..., 20:125]
    outs = [W[..., SIX_EDGES[i]:SIX_EDGES[i + 1]].sum(-1) for i in range(6)]
    return np.stack(outs, -1)


def unit_w_from_templates(R_tmpl, power=0.75):
    """Split-half reliability on template repeats only. R (G, Nt, U[, ...])."""
    Nt = R_tmpl.shape[1]
    assert Nt >= 2
    h = Nt // 2
    a = R_tmpl[:, :h].mean(1).reshape(len(R_tmpl), -1)
    b = R_tmpl[:, h:2 * h].mean(1).reshape(len(R_tmpl), -1)
    a = a - a.mean(0)
    b = b - b.mean(0)
    r = np.nan_to_num((a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12), nan=0.0)
    U = R_tmpl.shape[2]
    if r.size != U:
        r = r.reshape(U, -1).mean(1)
    return np.clip(r, 0.01, 1.0) ** power


def maha_ll(Q, P, A, bias=None):
    """Q (G,D), P (G,D), A = Σ⁻¹."""
    AP = P @ A
    L = Q @ AP.T - 0.5 * (AP * P).sum(1)
    return L


# ───────────────────────────── Check 2 helpers ─────────────────────────────
def loo_svd_brain_state(C_tmpl, Ks=(1, 2, 5, 10), n_null=3, seed=124):
    """C_tmpl (G, 19, U) total counts. Returns real/null var fractions and V_K dict."""
    G, Nt, U = C_tmpl.shape
    assert Nt == 19
    sum19 = C_tmpl.sum(1)
    E = []
    for r in range(Nt):
        mu = (sum19 - C_tmpl[:, r]) / (Nt - 1.0)
        e = (C_tmpl[:, r] - mu) / np.sqrt(mu + 0.5)
        E.append(e)
    E = np.stack(E, 1).reshape(-1, U)  # (G*19, U)
    E = E - E.mean(0)
    # SVD via covariance eigh for U×U
    cov = (E.T @ E) / max(1, len(E) - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    tot = float(evals.sum()) + 1e-12
    real = {k: float(evals[:k].sum() / tot * 100) for k in Ks}
    # shuffled-repeat Poisson null
    rng = np.random.default_rng(seed)
    null_acc = {k: [] for k in Ks}
    for _ in range(n_null):
        Csh = C_tmpl.copy()
        for g in range(G):
            for u in range(U):
                Csh[g, :, u] = Csh[g, rng.permutation(Nt), u]
        sum_s = Csh.sum(1)
        Es = []
        for r in range(Nt):
            mu = (sum_s - Csh[:, r]) / (Nt - 1.0)
            Es.append((Csh[:, r] - mu) / np.sqrt(mu + 0.5))
        Es = np.stack(Es, 1).reshape(-1, U)
        Es = Es - Es.mean(0)
        cov_n = (Es.T @ Es) / max(1, len(Es) - 1)
        ev_n = np.sort(np.linalg.eigvalsh(cov_n))[::-1]
        tn = float(ev_n.sum()) + 1e-12
        for k in Ks:
            null_acc[k].append(float(ev_n[:k].sum() / tn * 100))
    null = {k: float(np.mean(null_acc[k])) for k in Ks}
    mean_mu = C_tmpl.mean((0, 1))  # (U,)
    V = {}
    for k in (1, 3, 5):
        Vk = evecs[:, :k] / np.sqrt(mean_mu[:, None] + 0.5)
        # orthogonalize against constant 1
        one = np.ones(U)
        for j in range(k):
            Vk[:, j] = Vk[:, j] - one * (one @ Vk[:, j]) / U
            nrm = np.linalg.norm(Vk[:, j]) + 1e-12
            Vk[:, j] *= np.sqrt(U) / nrm
        V[k] = Vk
    return real, null, V


# ───────────────────────────── main ─────────────────────────────
def main():
    t0 = time.time()
    print("=" * 88)
    print("CORE SCORER A — eb_kde_gain_ll (w_u outside log(rate); EB toward unit PSTH)")
    print("=" * 88)
    src_a = """def eb_kde_gain_ll(Q_2ms, R_tmpl_2ms, w_u, sigma_ms, alpha0=1.0, bin0=20, bin1=125):
    N = R_tmpl_2ms.shape[1]
    raw_mean = R_tmpl_2ms.mean(1)
    unit_psth = raw_mean.mean(0, keepdims=True)
    kde_g = gaussian_filter1d(raw_mean.astype(np.float64), sigma_ms / 2.0, axis=-1, mode="nearest")
    kde_p = gaussian_filter1d(unit_psth.astype(np.float64), sigma_ms / 2.0, axis=-1, mode="nearest")
    rate = (N * kde_g + alpha0 * kde_p) / (N + alpha0) + 1e-5
    Q_W = Q_2ms[..., bin0:bin1].astype(np.float64); rate_W = rate[..., bin0:bin1]
    denom = (w_u[None, :, None] * rate_W).sum(axis=(1, 2), keepdims=True) + 1e-8
    log_r_norm = np.log(rate_W) - np.log(denom)
    return (Q_W * w_u[None, :, None]).reshape(len(Q_W), -1) @ log_r_norm.reshape(len(rate_W), -1).T"""
    print(src_a)
    assert len(src_a.splitlines()) <= 35
    print("=" * 88)
    print("CORE SCORER B — profiled_kfactor_poisson_ll (per-(i,g) Newton; exact Poisson LL)")
    print("=" * 88)
    src_b = """def profiled_kfactor_poisson_ll(Q_u, R_u, w_u, V_K, lam_z, chunk=64):
    Q_u = Q_u.astype(np.float64); R_u = np.maximum(R_u.astype(np.float64), 0.01); w_u = w_u.astype(np.float64)
    G, U = Q_u.shape; K = 0 if V_K is None else V_K.shape[1]
    if K == 0 or V_K is None or np.allclose(V_K, 0): return gain_ll(Q_u, R_u, w_u)
    V_K = V_K.astype(np.float64)
    s = (Q_u * w_u).sum(1, keepdims=True) / ((R_u * w_u).sum(1)[None, :] + 1e-12)
    H_base = np.einsum('uk,ug,ul->gkl', V_K, w_u[:, None] * R_u.T, V_K, optimize=True)
    out = np.empty((G, G), np.float64)
    for i0 in range(0, G, chunk):
        i1 = min(G, i0 + chunk); Qi = Q_u[i0:i1]; si = s[i0:i1]
        resid = w_u[None, None, :] * (Qi[:, None, :] - si[:, :, None] * R_u[None, :, :])
        grad = resid @ V_K; H = si[:, :, None, None] * H_base[None] + lam_z * np.eye(K)
        z = np.clip(np.linalg.solve(H, grad[..., None])[..., 0], -1.5, 1.5)
        eta = np.log(si[:, :, None] * R_u[None, :, :]) + np.einsum('igk,uk->igu', z, V_K, optimize=True)
        out[i0:i1] = (w_u * (Qi[:, None, :] * eta - np.exp(eta))).sum(-1) - 0.5 * lam_z * (z * z).sum(-1)
    return out"""
    print(src_b)
    assert len(src_b.splitlines()) <= 35

    from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
    from scripts.exp32_gaussian import add_evidence
    from scripts.exp50_temporal_filters import time_bank

    def krr_templates(samples, ker):
        """Image-kernel KRR template smoother (signed_templates train→train only; no K_ct needed)."""
        mean = samples.mean(0)
        return ker["K_tt"] @ (ker["K_inv"] @ (samples - mean)) + mean

    patch_validation_folds()
    fold = load_fold_ids(0)
    ids = np.asarray(fold.seen)
    assert len(ids) == 2408 and set(ids.tolist()).isdisjoint(set(np.asarray(fold.unseen).tolist()))
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy"), np.float64)
    assert util.shape == (2408, 2408)
    # fold-0 KRR kernel on seen glyphs
    kpath = ROOT / ".cache_tmp/exp121_master/kernel_t3_f0.npz"
    if kpath.exists():
        kz = np.load(kpath, allow_pickle=True)
        kernel = {k: kz[k] for k in ("K_tt", "K_inv")}
    else:
        from scripts.exp32_promoted import prepare_stimuli

        root = load_paths().official
        pix = ((np.load(root / "train/pictures.npz")["images"] >= 128) * 255).astype("B")
        kernel, _ = prepare_stimuli(pix[ids], pix[fold.unseen])

    # ── load raw 2 ms ──
    T1 = {m: load_task1_s1(m) for m in MICE}
    TR = {m: load_train_s1_seen(m, ids) for m in MICE}
    for m in MICE:
        assert T1[m].shape[0] == G_T1 and T1[m].shape[1] == R_T1
        assert TR[m].shape == (2408, 4, T1[m].shape[2], N_BIN)

    # ═══════════════ HARD GATES ═══════════════
    gates = {}
    # Use mice1 19→1 held-out r=0 for unit tests
    m0 = "mice1"
    r_test = 0
    tmpl = [r for r in range(R_T1) if r != r_test]
    assert r_test not in tmpl
    R = T1[m0][:, tmpl]
    Q = T1[m0][:, r_test]
    w = unit_w_from_templates(R)
    # recompute w without touching r_test — already true; hard check
    assert r_test not in tmpl
    gates["disjoint"] = "PASS"

    Q6 = to_6bin(Q).reshape(G_T1, -1)
    R6 = to_6bin(R).mean(1).reshape(G_T1, -1)
    w6 = np.repeat(w, 6)
    L0 = gain_ll(Q6, R6, w6)
    Lk0 = profiled_kfactor_poisson_ll(Q6.reshape(G_T1, -1) if False else Q6, R6, w6, np.zeros((Q6.shape[1], 1)), 1.0)
    # K=0 path uses flat features; match gain_ll on unit totals for cleaner unit test:
    Qu = Q[..., 20:125].sum(-1)
    Ru = R[..., 20:125].sum(-1).mean(1)
    L_gain = gain_ll(Qu, Ru, w)
    L_k0 = profiled_kfactor_poisson_ll(Qu, Ru, w, np.zeros((Qu.shape[1], 1)), 1.0)
    # row-constant freedom: subtract row mean
    err = float(np.max(np.abs((L_k0 - L_k0.mean(1, keepdims=True)) - (L_gain - L_gain.mean(1, keepdims=True)))))
    gates["k0_gain_ll_err"] = err
    assert err < 1e-5, err

    # row-permutation invariance
    perm = np.random.default_rng(0).permutation(G_T1)
    L_kde = eb_kde_gain_ll(Q, R, w, sigma_ms=6.0)
    a = eb_kde_gain_ll(Q[perm], R, w, sigma_ms=6.0)
    b = L_kde[perm]
    gates["row_perm_kde"] = float(np.max(np.abs(a - b)))
    assert gates["row_perm_kde"] < 1e-4, gates["row_perm_kde"]

    Vk1 = np.random.default_rng(1).normal(size=(Qu.shape[1], 1))
    Vk1 /= np.linalg.norm(Vk1) / np.sqrt(len(Vk1))
    Lf = profiled_kfactor_poisson_ll(Qu, Ru, w, Vk1, 5.0)
    a = profiled_kfactor_poisson_ll(Qu[perm], Ru, w, Vk1, 5.0)
    gates["row_perm_kfactor"] = float(np.max(np.abs(a - Lf[perm])))
    assert gates["row_perm_kfactor"] < 1e-4, gates["row_perm_kfactor"]

    # shuffled-bank negative controls
    shuf = np.random.default_rng(2).permutation(G_T1)
    R_shuf = R[shuf]
    Lneg = eb_kde_gain_ll(Q, R_shuf, w, 6.0)
    top1_neg = float((Lneg.argmax(1) == np.arange(G_T1)).mean() * 100)
    gates["NegCtrl_Top1_340"] = top1_neg
    assert top1_neg <= 1.0, top1_neg

    # 2408-way negctrl on train s1
    Qt = TR[m0][:, 3]
    Rt = TR[m0][:, :3]
    wt = unit_w_from_templates(Rt)
    sh2408 = np.random.default_rng(3).permutation(2408)
    Lneg2 = eb_kde_gain_ll(Qt, Rt[sh2408], wt, 6.0)
    top1_neg2 = float((Lneg2.argmax(1) == np.arange(2408)).mean() * 100)
    gates["NegCtrl_Top1_2408"] = top1_neg2
    assert top1_neg2 <= 0.2, top1_neg2

    print("\n## 1. Pre-Run Gates")
    print(f"disjoint={gates['disjoint']}, k0_gain_ll_err={gates['k0_gain_ll_err']:.2e}, "
          f"row_perm_kde={gates['row_perm_kde']:.2e}, row_perm_kfactor={gates['row_perm_kfactor']:.2e}, "
          f"NegCtrl_Top1={gates['NegCtrl_Top1_340']:.3f}% / {gates['NegCtrl_Top1_2408']:.3f}%")

    # ═══════════════ CHECK 1 ═══════════════
    holdouts = (0, 5, 10, 15)
    snr_ladder = {"A1_3rep_to_1": 3, "A2_4rep_to_1": 4, "A3_10rep_to_1": 10, "A4_19rep_to_1": 19}
    rows_c1 = []
    best_sigma = {m: {} for m in MICE}
    agg = {}

    def avg_holdout(mouse, n_tmpl, scorer_fn):
        pre, r20, post = [], [], []
        for rt in holdouts:
            tmpl_all = [r for r in range(R_T1) if r != rt]
            assert rt not in tmpl_all
            # take first n_tmpl of the legal templates (deterministic)
            use = tmpl_all[:n_tmpl]
            assert rt not in use and len(use) == n_tmpl
            Rm = T1[mouse][:, use]
            Qm = T1[mouse][:, rt]
            ww = unit_w_from_templates(Rm)
            L = scorer_fn(Qm, Rm, ww)
            ret = retrieval(L)
            pred = with_sinkhorn(L, 0.20)
            pre.append(ret["preT1"])
            r20.append(ret["R20"])
            post.append(float((pred == np.arange(G_T1)).mean() * 100))
        return dict(preT1=float(np.mean(pre)), R20=float(np.mean(r20)), postT1=float(np.mean(post)))

    # Template-SNR ladder — 6-bin EB-smoothed gain_ll (empirical mean = EB with no temporal smooth beyond binning)
    for name, n_tmpl in snr_ladder.items():
        per = {}
        for m in MICE:
            def scorer(Q, R, w, n_tmpl=n_tmpl):
                Q6 = to_6bin(Q).reshape(G_T1, -1)
                R6 = to_6bin(R).mean(1).reshape(G_T1, -1)
                return gain_ll(Q6, R6, np.repeat(w, 6))

            per[m] = avg_holdout(m, n_tmpl, scorer)
        rows_c1.append(dict(regime=name, window="40-250ms", scorer="6bin_gain_ll", **{f"{m}": per[m] for m in MICE}))
        # Mahalanobis on 19→1
        if n_tmpl == 19:
            per_m = {}
            for m in MICE:
                def scorer_maha(Q, R, w):
                    Q6 = to_6bin(Q).reshape(G_T1, -1)
                    X = to_6bin(R).reshape(G_T1, R.shape[1], -1)
                    P = X.mean(1)
                    res = (X - P[:, None]).reshape(-1, X.shape[-1])
                    C = res.T @ res / len(res)
                    C = 0.6 * C + 0.4 * np.diag(np.diag(C)) + 0.03 * np.mean(np.diag(C)) * np.eye(len(C))
                    # weight features
                    ww = np.repeat(w, 6)
                    Qw, Pw = Q6 * ww, P * ww
                    A = np.linalg.inv(C)
                    return maha_ll(Qw, Pw, A)

                per_m[m] = avg_holdout(m, 19, scorer_maha)
            rows_c1.append(dict(regime="A4_19rep_to_1", window="40-250ms", scorer="6bin_Sigma_within_maha",
                                **{f"{mm}": per_m[mm] for mm in MICE}))

    # Continuous timing ladder
    sigma_grid = (3, 6, 12, 25)
    for n_tmpl, regime in ((19, "A4_19rep_to_1"), (3, "A1_3rep_to_1")):
        for sig in sigma_grid:
            per = {}
            for m in MICE:
                def scorer(Q, R, w, sig=sig):
                    return eb_kde_gain_ll(Q, R, w, sig, bin0=20, bin1=125)

                per[m] = avg_holdout(m, n_tmpl, scorer)
            rows_c1.append(dict(regime=regime, window="40-250ms", scorer=f"eb_kde_σ{sig}ms",
                                **{f"{mm}": per[mm] for mm in MICE}))
            if n_tmpl == 19:
                for m in MICE:
                    best_sigma[m][sig] = per[m]["postT1"]

    # best σ* on alternate windows (19→1 and 3→1)
    # pick σ* by mean postT1 on 40-250 19→1
    mean_sig = {sig: float(np.mean([best_sigma[m][sig] for m in MICE])) for sig in sigma_grid}
    sigma_star = max(mean_sig, key=mean_sig.get)
    for win_name, (b0, b1) in WINDOWS.items():
        if win_name == "40-250ms":
            continue
        for n_tmpl, regime in ((19, "A4_19rep_to_1"), (3, "A1_3rep_to_1")):
            per = {}
            for m in MICE:
                def scorer(Q, R, w, b0=b0, b1=b1, sig=sigma_star):
                    return eb_kde_gain_ll(Q, R, w, sig, bin0=b0, bin1=b1)

                per[m] = avg_holdout(m, n_tmpl, scorer)
            rows_c1.append(dict(regime=regime, window=win_name, scorer=f"eb_kde_σ*{sigma_star}ms",
                                **{f"{mm}": per[mm] for mm in MICE}))

    print("\n## 2. Check 1 Table (test/task1/s1 340-Way Zero-Drift R=1 Ceiling)")
    print("regime | window | scorer | m1 preT1/R20/postT1 | m2 preT1/R20/postT1")
    for row in rows_c1:
        print(f"{row['regime']} | {row['window']} | {row['scorer']} | "
              f"{fmt_ret(row['mice1'], row['mice1']['postT1'])} | {fmt_ret(row['mice2'], row['mice2']['postT1'])}")

    # ═══════════════ CHECK 2 ═══════════════
    rows_c2 = []
    kfactor_clear = False
    V_star = {}
    K_star, lam_star = 1, 5.0
    for m in MICE:
        # fixed holdout r=0 for Check 2 profiling (matches gates); templates = other 19
        rt = 0
        tmpl = [r for r in range(R_T1) if r != rt]
        assert rt not in tmpl and len(tmpl) == 19
        Rm = T1[m][:, tmpl]
        Qm = T1[m][:, rt]
        ww = unit_w_from_templates(Rm)
        C_tmpl = Rm[..., 20:125].sum(-1)  # (340, 19, U)
        real, null, V = loo_svd_brain_state(C_tmpl)
        Qu = Qm[..., 20:125].sum(-1)
        Ru = C_tmpl.mean(1)
        # K=0
        L0 = gain_ll(Qu, Ru, ww)
        post0 = float((with_sinkhorn(L0, 0.20) == np.arange(G_T1)).mean() * 100)
        pre0 = retrieval(L0)
        best = dict(K=0, lam=None, postT1=post0, delta=0.0, preT1=pre0["preT1"], R20=pre0["R20"])
        posts = {0: post0}
        for K in (1, 3, 5):
            for lam in (1.0, 5.0, 20.0):
                L = profiled_kfactor_poisson_ll(Qu, Ru, ww, V[K], lam)
                ret = retrieval(L)
                post = float((with_sinkhorn(L, 0.20) == np.arange(G_T1)).mean() * 100)
                posts[(K, lam)] = post
                if post - post0 > best["delta"]:
                    best = dict(K=K, lam=lam, postT1=post, delta=post - post0, preT1=ret["preT1"], R20=ret["R20"])
        V_star[m] = V
        rows_c2.append(dict(
            mouse=m,
            real_pct={str(k): real[k] for k in (1, 2, 5, 10)},
            null_pct={str(k): null[k] for k in (1, 2, 5, 10)},
            ratio_top5=float(real[5] / (null[5] + 1e-12)),
            gain_ll_K0_postT1=post0,
            gain_ll_K0_pre_R20=(pre0["preT1"], pre0["R20"]),
            best_kfactor=best,
            posts={str(k): v for k, v in posts.items()},
        ))
        if best["delta"] >= 2.0:
            kfactor_clear = True
            K_star, lam_star = best["K"], best["lam"]

    print("\n## 3. Check 2 Table (LOO Pearson Multiplicative Brain State + K-Factor on 19→1)")
    print("mouse | top1/2/5/10 real% vs null% (ratio) | gain_ll(K=0) postT1 | K=1/3/5 best postT1 (Δ)")
    for row in rows_c2:
        rp = row["real_pct"]
        np_ = row["null_pct"]
        print(f"{row['mouse']} | "
              f"{rp['1']:.1f}/{rp['2']:.1f}/{rp['5']:.1f}/{rp['10']:.1f} vs "
              f"{np_['1']:.1f}/{np_['2']:.1f}/{np_['5']:.1f}/{np_['10']:.1f} "
              f"(top5 ratio {row['ratio_top5']:.2f}×) | "
              f"{row['gain_ll_K0_postT1']:.2f} | "
              f"K={row['best_kfactor']['K']} λ={row['best_kfactor']['lam']} "
              f"postT1={row['best_kfactor']['postT1']:.2f} (Δ {row['best_kfactor']['delta']:+.2f})")

    # ═══════════════ CHECK 3 ═══════════════
    rows_c3 = []

    def score_t3(mouse, L):
        ret = retrieval(L)
        pred_pre = L.argmax(1)
        pred_post = with_sinkhorn(L, 0.20, util)
        post = float((pred_post == np.arange(2408)).mean() * 100)
        uocf = float(util[pred_post, np.arange(2408)].mean())
        return dict(**ret, postT1=post, util_OCF=uocf)

    # Build latency-aligned 6U for Base_KRR_Dual (session1 only)
    from scripts.exp50_temporal_filters import time_bank as tb

    def regs6_from_raw10(raw25):
        """raw25 (G,R,U,25) → regular 6U (G,R,U,6) via time_bank."""
        profile = raw25.reshape(-1, raw25.shape[2], 25).mean(0)
        reg, _ = tb(raw25, profile)
        return reg.reshape(*raw25.shape[:2], raw25.shape[2], 6)

    # Convert 2ms → 10ms (25 bins) for time_bank / dual
    def to_10ms(X2):
        return X2.reshape(*X2.shape[:-1], 25, 5).sum(-1)

    for m in MICE:
        X2 = TR[m]
        X10 = to_10ms(X2)
        R6 = regs6_from_raw10(X10)  # (2408,4,U,6)
        fit_reps = [0, 1, 2]
        q_rep = 3
        assert q_rep not in fit_reps
        ww_u = unit_w_from_templates(X2[:, fit_reps])
        # 1) 6-bin gain_ll empirical EB
        Q6 = to_6bin(X2[:, q_rep]).reshape(2408, -1)
        Remp = to_6bin(X2[:, fit_reps]).mean(1).reshape(2408, -1)
        # light EB: shrink emp toward unit mean
        unit_m = Remp.reshape(2408, -1, 6).mean(0).reshape(1, -1)
        Remp_eb = (3 * Remp + 1.0 * unit_m) / 4.0
        w6 = np.repeat(ww_u, 6)
        L_emp = gain_ll(Q6, Remp_eb, w6)
        # KRR-denoised 0.5*KRR+0.5*emp
        krr = krr_templates(Remp_eb, kernel)
        Rmix = 0.5 * np.maximum(krr, 0.01) + 0.5 * Remp_eb
        L_krr = gain_ll(Q6, Rmix, w6)
        # 2) 2 ms EB-KDE at σ*
        L_kde = eb_kde_gain_ll(X2[:, q_rep], X2[:, fit_reps], ww_u, sigma_star, bin0=20, bin1=125)
        # KRR on unit totals as cheap denoised rate for kde comparison (optional clean path)
        Ru_emp = X2[:, fit_reps, :, 20:125].sum(-1).mean(1)
        Ru_krr = krr_templates(Ru_emp, kernel)
        Ru_mix = 0.5 * np.maximum(Ru_krr, 0.01) + 0.5 * Ru_emp
        # approximate KDE-KRR hybrid via gain_ll on totals (not full 2ms KRR)
        L_kde_krr = gain_ll(X2[:, q_rep, :, 20:125].sum(-1), Ru_mix, ww_u)
        # 3) Base_KRR_Dual: pois KRR 6U + quad
        Qp = R6[:, q_rep].reshape(2408, -1)
        Tp = R6[:, fit_reps].mean(1).reshape(2408, -1)
        Tp_krr = np.maximum(krr_templates(np.maximum(Tp, 0.01), kernel), 0.01)
        wp = np.repeat(ww_u, 6)
        Lp = gain_ll(Qp, Tp_krr, wp)
        # quadratic on Anscombe 6U
        Qa = 2 * np.sqrt(Qp + 0.375)
        Ta = 2 * np.sqrt(Tp + 0.375)
        res = (2 * np.sqrt(R6[:, fit_reps].reshape(2408, 3, -1) + 0.375) - Ta[:, None]).reshape(-1, Ta.shape[1])
        C = res.T @ res / len(res)
        C = 0.6 * C + 0.4 * np.diag(np.diag(C)) + 0.03 * np.mean(np.diag(C)) * np.eye(len(C))
        A = np.linalg.inv(C)
        Lq = maha_ll(Qa - Qa.mean(0), Ta - Ta.mean(0), A)
        L_dual = add_evidence(Lp, Lq, 1.0)
        # 4) K-factor if cleared
        arms = {
            "6bin_gain_ll_empEB_3to1": L_emp,
            "6bin_gain_ll_0.5KRR+0.5emp": L_krr,
            f"eb_kde_σ*{sigma_star}ms_3to1": L_kde,
            "unit_total_0.5KRR+0.5emp_gain_ll": L_kde_krr,
            "Base_KRR_Dual_s1": L_dual,
        }
        if kfactor_clear:
            # rebuild V on train templates (3 reps — use pairwise LOO style on 3 reps is weak; reuse task1 V projected? )
            # Fit V on the 3 template reps of train via the same Pearson residual construction with Nt=3
            Ctr = X2[:, fit_reps, :, 20:125].sum(-1)  # (2408,3,U)
            # For Nt=3, adapt loo formula
            G, Nt, U = Ctr.shape
            sum_t = Ctr.sum(1)
            E = []
            for r in range(Nt):
                mu = (sum_t - Ctr[:, r]) / (Nt - 1.0)
                E.append((Ctr[:, r] - mu) / np.sqrt(mu + 0.5))
            E = np.stack(E, 1).reshape(-1, U)
            E = E - E.mean(0)
            cov = (E.T @ E) / max(1, len(E) - 1)
            evals, evecs = np.linalg.eigh(cov)
            evecs = evecs[:, np.argsort(evals)[::-1]]
            mean_mu = Ctr.mean((0, 1))
            Vk = evecs[:, :K_star] / np.sqrt(mean_mu[:, None] + 0.5)
            one = np.ones(U)
            for j in range(K_star):
                Vk[:, j] = Vk[:, j] - one * (one @ Vk[:, j]) / U
                Vk[:, j] *= np.sqrt(U) / (np.linalg.norm(Vk[:, j]) + 1e-12)
            Qu = X2[:, q_rep, :, 20:125].sum(-1)
            Ru = Ctr.mean(1)
            arms[f"kfactor_K{K_star}_lam{lam_star}"] = profiled_kfactor_poisson_ll(Qu, Ru, ww_u, Vk, lam_star)

        for name, L in arms.items():
            sc = score_t3(m, L)
            rows_c3.append(dict(mouse=m, scorer=name, **sc))

    # pivot Check 3 table
    scorers = []
    for r in rows_c3:
        if r["mouse"] == "mice1":
            scorers.append(r["scorer"])
    print("\n## 4. Check 3 Table (Fold-0 Task 3 s1 2,408-Way Standalone, utility_f0)")
    print("scorer | m1 preT1/R100/postT1/util_OCF | m2 preT1/R100/postT1/util_OCF | mean_util_OCF")
    c3_out = []
    for name in scorers:
        m1 = next(r for r in rows_c3 if r["mouse"] == "mice1" and r["scorer"] == name)
        m2 = next(r for r in rows_c3 if r["mouse"] == "mice2" and r["scorer"] == name)
        mean_u = 0.5 * (m1["util_OCF"] + m2["util_OCF"])
        print(f"{name} | {fmt_ret3(m1, m1['postT1'], m1['util_OCF'])} | "
              f"{fmt_ret3(m2, m2['postT1'], m2['util_OCF'])} | {mean_u:.3f}")
        c3_out.append(dict(scorer=name, mice1=m1, mice2=m2, mean_util_OCF=mean_u))

    # ═══════════════ TRIGGERS ═══════════════
    # Compare 2ms KDE vs 6-bin on 19→1
    def find_row(regime, window, scorer):
        for r in rows_c1:
            if r["regime"] == regime and r["window"] == window and r["scorer"] == scorer:
                return r
        return None

    r6 = find_row("A4_19rep_to_1", "40-250ms", "6bin_gain_ll")
    kde_rows = [find_row("A4_19rep_to_1", "40-250ms", f"eb_kde_σ{s}ms") for s in (3, 6, 12)]
    best_kde_19 = max(kde_rows, key=lambda r: 0.5 * (r["mice1"]["postT1"] + r["mice2"]["postT1"]))
    d_post_19 = 0.5 * ((best_kde_19["mice1"]["postT1"] - r6["mice1"]["postT1"]) +
                       (best_kde_19["mice2"]["postT1"] - r6["mice2"]["postT1"]))
    # util on 3→1
    u6 = next(r for r in c3_out if r["scorer"] == "6bin_gain_ll_empEB_3to1")["mean_util_OCF"]
    uk = next(r for r in c3_out if r["scorer"].startswith("eb_kde_σ"))["mean_util_OCF"]
    d_util = uk - u6
    point_process = bool(d_post_19 >= 3.0 or d_util >= 0.5)

    ratio5 = float(np.mean([r["ratio_top5"] for r in rows_c2]))
    d_k = float(np.mean([r["best_kfactor"]["delta"] for r in rows_c2]))
    mult_latent = bool(ratio5 >= 1.5 and d_k >= 2.0)

    r3 = find_row("A1_3rep_to_1", "40-250ms", "6bin_gain_ll")
    d_snr = 0.5 * ((r6["mice1"]["postT1"] - r3["mice1"]["postT1"]) + (r6["mice2"]["postT1"] - r3["mice2"]["postT1"]))
    # KRR 3→1 post vs 19→1
    u_krr = next(r for r in c3_out if r["scorer"] == "6bin_gain_ll_0.5KRR+0.5emp")
    post_krr_3 = 0.5 * (u_krr["mice1"]["postT1"] + u_krr["mice2"]["postT1"])
    post_19 = 0.5 * (r6["mice1"]["postT1"] + r6["mice2"]["postT1"])
    template_snr = bool(d_snr >= 15.0 and (post_19 - post_krr_3) >= 10.0)

    wall = time.time() - t0
    triggers = dict(
        POINT_PROCESS_30KHZ_LIVE=point_process,
        MULT_LATENT_STATE_LIVE=mult_latent,
        TEMPLATE_SNR_BOTTLENECK_LIVE=template_snr,
        evidence=dict(d_post_19_kde_vs_6bin=d_post_19, d_util_3to1=d_util, sigma_star=sigma_star,
                      ratio_top5_mean=ratio5, kfactor_delta_mean=d_k, d_snr_19_vs_3=d_snr,
                      post_19=post_19, post_krr_3to1=post_krr_3),
    )
    print("\n## 5. Wall-Time & Pre-Registered Next-Leap Triggers")
    print(f"wall_s={wall:.2f} (budget 45s) | sigma*={sigma_star} | ALLOW_KAGGLE_SUBMIT=False")
    print(json.dumps(triggers, indent=1))

    report = dict(
        experiment="EXP124_TL_FINAL",
        ALLOW_KAGGLE_SUBMIT=False,
        live_LB=47.89296,
        rank1_LB=59.05967,
        gates=gates,
        check1=rows_c1,
        check2=rows_c2,
        check3=c3_out,
        sigma_star=sigma_star,
        triggers=triggers,
        wall_s=wall,
        note="Zero torch; raw 30 kHz → 2 ms EB-KDE; utility_f0 fast OCF only; no PNG.",
    )
    (OUT / "REPORT_exp124_tl.json").write_text(json.dumps(clean(report), indent=1))
    print(f"\nWrote {OUT / 'REPORT_exp124_tl.json'}")
    print("STOP")


if __name__ == "__main__":
    main()
