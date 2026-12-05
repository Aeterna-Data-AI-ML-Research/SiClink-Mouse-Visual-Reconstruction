#!/usr/bin/env python3
"""EXP125_TL_FINAL — stimulus-free monitors → non-scalar η_diff → state-conditioned 6-bin gain_ll.

Pure NumPy/SciPy CPU. ZERO torch. ZERO training. ALLOW_KAGGLE_SUBMIT=False.
Saves runs/exp125_brainstate_monitors/REPORT_exp125_tl.json and STOP.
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

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False
assert "torch" not in sys.modules

OUT = ROOT / "runs/exp125_brainstate_monitors"
OUT.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
G_T1, R_T1 = 340, 20
SIX_EDGES = np.array([0, 17, 35, 52, 70, 87, 105], np.int64)  # partitions of 2ms bins 20:125 (40–250 ms)
LAMS = np.array([1.0, 10.0, 100.0, 1000.0, 10000.0])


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


# ───────────────────────────── core (printed ≤35 lines each) ─────────────────────────────
def fit_monitor_eigh_ridge(M_tr, Y_eta_tr, lams):
    """Single eigh sweep ridge: M_tr (N,D), Y (N,U). Returns W (D,U) for best λ by leave-one-fold MSE."""
    M = M_tr - M_tr.mean(0)
    Y = Y_eta_tr - Y_eta_tr.mean(0)
    N, D = M.shape
    gram = (M.T @ M) / max(N, 1)
    evals, evecs = np.linalg.eigh(gram)
    MtY = M.T @ Y / max(N, 1)
    # 3-fold CV over rows
    folds = np.array_split(np.random.default_rng(125).permutation(N), 3)
    best_lam, best_mse = lams[0], np.inf
    for lam in lams:
        mse = 0.0
        for hold in folds:
            tr = np.setdiff1d(np.arange(N), hold, assume_unique=False)
            Mt, Yt = M[tr], Y[tr]
            g = (Mt.T @ Mt) / max(len(tr), 1)
            ev, ec = np.linalg.eigh(g)
            coef = ec @ ((ec.T @ (Mt.T @ Yt / max(len(tr), 1))) / (ev[:, None] + lam))
            pred = M[hold] @ coef
            mse += float(((pred - Y[hold]) ** 2).mean())
        mse /= 3
        if mse < best_mse:
            best_mse, best_lam = mse, float(lam)
    W = evecs @ ((evecs.T @ MtY) / (evals[:, None] + best_lam))
    return W, best_lam


def gain_ll(count, rate, w):
    rate = np.maximum(rate.astype(np.float64), 0.01)
    weighted = count.astype(np.float64) * w
    return weighted @ np.log(rate).T - weighted.sum(1, keepdims=True) * np.log((rate * w).sum(1))


def state_conditioned_gain_ll(C_q_6, R_bank_6, w_6, eta_hat_u):
    """Exact profiled Poisson LL for λ[i,g,u,t] = s[i,g] * exp(η[i,u]) * R[g,u,t]. NO c*exp(-η) scaling."""
    C = C_q_6.astype(np.float64)
    R = np.maximum(R_bank_6.astype(np.float64), 0.01)
    w = w_6.astype(np.float64)
    eta = eta_hat_u.astype(np.float64)
    # C,R: (G,U,6); w: (U,6) or broadcast; eta: (G,U)
    if w.ndim == 1:
        w = np.repeat(w[:, None], 6, axis=1)
    R_sum_u = (w[None] * R).sum(-1)  # (G, U)
    denom = np.exp(eta) @ R_sum_u.T  # (G, G)
    L = (C * w[None]).reshape(len(C), -1) @ np.log(R).reshape(len(R), -1).T
    L = L - (C * w[None]).sum(axis=(1, 2))[:, None] * np.log(denom + 1e-12)
    return L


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
    return p / p.sum(1, keepdims=True)


def retrieval(L):
    G = len(L)
    rank = (L > L[np.arange(G), np.arange(G)][:, None]).sum(1)
    return dict(preT1=float((rank == 0).mean() * 100), R20=float((rank < 20).mean() * 100),
                R100=float((rank < 100).mean() * 100))


def post_top1(L, tau=0.20, util=None):
    p = posterior(L, tau)
    pred = (p @ util.T).argmax(1) if util is not None else p.argmax(1)
    return float((pred == np.arange(len(L))).mean() * 100), pred


def r2_score(y, yhat):
    y = y.astype(np.float64)
    yhat = yhat.astype(np.float64)
    ss_res = ((y - yhat) ** 2).sum()
    ss_tot = ((y - y.mean(0)) ** 2).sum()
    return float(1.0 - ss_res / (ss_tot + 1e-12))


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
    X = np.bincount((tr * U + ui) * 125 + ss // 60, minlength=nT * U * 125).reshape(nT, U, 125)
    return X.astype(np.float32), d


def load_task1_s1(mouse):
    root, blocks = _catalog()
    e = next(b for b in blocks if b.get("task") == "task1" and b["mouse"] == mouse and b["session"] == "session1")
    X, d = load_block_2ms(root / e["path"], int(e["n_units"]))
    assert len(d["group_ptr"]) == G_T1 + 1 and (np.diff(d["group_ptr"]) == R_T1).all()
    return X.reshape(G_T1, R_T1, -1, 125)


def load_train_sess_seen(mouse, session, ids):
    root, blocks = _catalog()
    e = next(b for b in blocks if b.get("split") == "train" and b["mouse"] == mouse and b["session"] == session)
    X, d = load_block_2ms(root / e["path"], int(e["n_units"]))
    order = np.lexsort((np.asarray(d["sample_ids"]).astype(str), np.asarray(d["target"], np.int64)))
    y = np.asarray(d["target"], np.int64)[order].reshape(2748, 4)
    assert (y == np.arange(2748)[:, None]).all()
    return X[order].reshape(2748, 4, -1, 125)[ids]


def to_6bin(X2):
    W = X2[..., 20:125]
    return np.stack([W[..., SIX_EDGES[i]:SIX_EDGES[i + 1]].sum(-1) for i in range(6)], -1)


def to_10ms(X2):
    return X2.reshape(*X2.shape[:-1], 25, 5).sum(-1)


def unit_w(R_tmpl, power=0.75):
    Nt = R_tmpl.shape[1]
    h = Nt // 2
    a = R_tmpl[:, :h].mean(1).reshape(len(R_tmpl), -1)
    b = R_tmpl[:, h:2 * h].mean(1).reshape(len(R_tmpl), -1)
    a, b = a - a.mean(0), b - b.mean(0)
    r = np.nan_to_num((a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12), nan=0.0)
    U = R_tmpl.shape[2]
    if r.size != U:
        r = r.reshape(U, -1).mean(1)
    return np.clip(r, 0.01, 1.0) ** power


def active_partition(R_tmpl):
    """R_tmpl (G,Nt,U,T2ms). Returns active, lowsel, highsel index arrays; r_split on active."""
    # mean rate on 40–250 ms
    rates = R_tmpl[..., 20:125].sum(-1).mean((0, 1))  # (U,)
    active = np.flatnonzero(rates >= 0.2)
    assert len(active) >= 4, len(active)
    # split-half reliability on active units
    Nt = R_tmpl.shape[1]
    h = Nt // 2
    A = R_tmpl[:, :h][:, :, active, 20:125].sum(-1).mean(1)  # G, A
    B = R_tmpl[:, h:2 * h][:, :, active, 20:125].sum(-1).mean(1)
    A, B = A - A.mean(0), B - B.mean(0)
    r = np.nan_to_num((A * B).sum(0) / (np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0) + 1e-12), nan=0.0)
    med = np.median(r)
    low = active[r <= med]
    high = active[r > med]
    if len(low) == 0 or len(high) == 0:  # tie-break
        order = np.argsort(r)
        low = active[order[: len(active) // 2]]
        high = active[order[len(active) // 2:]]
    assert set(low).isdisjoint(high)
    return active, low, high, r


def monitors_and_targets(X, tmpl, r_test, low, high, active, kind):
    """Build M_tr, Y_diff_tr from tmpl reps; M_te, Y_diff_te from r_test. X (G,R,U,125)."""
    assert r_test not in tmpl
    Rt = X[:, tmpl]
    Qt = X[:, r_test]
    # LOO multiplicative residual on 40–250 total counts for training reps
    C = Rt[..., 20:125].sum(-1)  # G,Nt,U
    Nt = C.shape[1]
    sum_t = C.sum(1)
    Y_list, M_list = [], []
    for j, r in enumerate(tmpl):
        mu = (sum_t - C[:, j]) / (Nt - 1.0)
        y_raw = (C[:, j] - mu) / (mu + 0.5)
        y_diff = y_raw - y_raw.mean(1, keepdims=True)
        M_list.append(monitor_features(Rt[:, j], kind, low, high, active))
        # targets: M1 → all active; M2/M3 → highsel only (store full-U with zeros on others later)
        Y_list.append(y_diff)
    M_tr = np.stack(M_list, 1).reshape(-1, M_list[0].shape[-1])  # G*Nt, D
    Y_tr = np.stack(Y_list, 1).reshape(-1, Y_list[0].shape[-1])  # G*Nt, U
    # held-out target (diagnostic): same LOO using all tmpl
    mu_te = C.mean(1)
    y_te_raw = (Qt[..., 20:125].sum(-1) - mu_te) / (mu_te + 0.5)
    y_te = y_te_raw - y_te_raw.mean(1, keepdims=True)
    M_te = monitor_features(Qt, kind, low, high, active)
    return M_tr, Y_tr, M_te, y_te


def monitor_features(trial, kind, low, high, active):
    """trial (G,U,125) → (G,D)."""
    pre = trial[..., 0:15].sum(-1)  # 0–30 ms @ 2 ms
    pop = pre.sum(1, keepdims=True)
    m1 = np.concatenate([pre[:, active], pop], 1)
    m2 = trial[:, low, 20:125].sum(-1)  # LowSel 40–250 totals
    if kind == "M1_PreOnset_0_30ms":
        return m1.astype(np.float64)
    if kind == "M2_LowSel_40_250ms":
        return m2.astype(np.float64)
    if kind == "M3_Combined":
        return np.concatenate([m1, m2], 1).astype(np.float64)
    if kind == "M4_Oracle_LOO_AllOtherUnits":
        # diagnostic: each unit's monitors = all other units' 40–250 counts (approx via full vector)
        return trial[..., 20:125].sum(-1).astype(np.float64)
    raise ValueError(kind)


def standardize_fit(M_tr, M_te):
    mu, sd = M_tr.mean(0), np.maximum(M_tr.std(0), 1e-6)
    return (M_tr - mu) / sd, (M_te - mu) / sd, mu, sd


def pcs_r2(Y, Yhat, k=5):
    """R² on top-k PCs of Y (columns = units)."""
    Yc = Y - Y.mean(0)
    cov = (Yc.T @ Yc) / max(len(Yc) - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    V = evecs[:, np.argsort(evals)[::-1][:k]]
    Z = Yc @ V
    Zhat = (Yhat - Yhat.mean(0)) @ V
    return r2_score(Z, Zhat)


def main():
    t0 = time.time()
    print("=" * 88)
    print("CORE A — fit_monitor_eigh_ridge (single eigh + λ CV)")
    print("=" * 88)
    src_a = '''def fit_monitor_eigh_ridge(M_tr, Y_eta_tr, lams):
    M = M_tr - M_tr.mean(0); Y = Y_eta_tr - Y_eta_tr.mean(0); N, D = M.shape
    gram = (M.T @ M) / max(N, 1); evals, evecs = np.linalg.eigh(gram); MtY = M.T @ Y / max(N, 1)
    folds = np.array_split(np.random.default_rng(125).permutation(N), 3)
    best_lam, best_mse = lams[0], np.inf
    for lam in lams:
        mse = 0.0
        for hold in folds:
            tr = np.setdiff1d(np.arange(N), hold); Mt, Yt = M[tr], Y[tr]
            g = (Mt.T @ Mt) / max(len(tr), 1); ev, ec = np.linalg.eigh(g)
            coef = ec @ ((ec.T @ (Mt.T @ Yt / max(len(tr), 1))) / (ev[:, None] + lam))
            mse += float(((M[hold] @ coef - Y[hold]) ** 2).mean())
        mse /= 3
        if mse < best_mse: best_mse, best_lam = mse, float(lam)
    W = evecs @ ((evecs.T @ MtY) / (evals[:, None] + best_lam)); return W, best_lam'''
    print(src_a)
    assert len(src_a.splitlines()) <= 35
    print("=" * 88)
    print("CORE B — state_conditioned_gain_ll (template-modulated; NO c*exp(-η))")
    print("=" * 88)
    src_b = '''def state_conditioned_gain_ll(C_q_6, R_bank_6, w_6, eta_hat_u):
    C = C_q_6.astype(np.float64); R = np.maximum(R_bank_6.astype(np.float64), 0.01)
    w = w_6.astype(np.float64); eta = eta_hat_u.astype(np.float64)
    if w.ndim == 1: w = np.repeat(w[:, None], 6, axis=1)
    R_sum_u = (w[None] * R).sum(-1)
    denom = np.exp(eta) @ R_sum_u.T
    L = (C * w[None]).reshape(len(C), -1) @ np.log(R).reshape(len(R), -1).T
    L = L - (C * w[None]).sum(axis=(1, 2))[:, None] * np.log(denom + 1e-12)
    return L'''
    print(src_b)
    assert len(src_b.splitlines()) <= 35

    from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
    from scripts.exp32_gaussian import add_evidence
    from scripts.exp50_temporal_filters import time_bank

    patch_validation_folds()
    fold = load_fold_ids(0)
    ids = np.asarray(fold.seen)
    assert len(ids) == 2408
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy"), np.float64)
    kpath = ROOT / ".cache_tmp/exp121_master/kernel_t3_f0.npz"
    kz = np.load(kpath, allow_pickle=True)
    kernel = {k: kz[k] for k in ("K_tt", "K_inv")}

    def krr_templates(samples):
        mean = samples.mean(0)
        return kernel["K_tt"] @ (kernel["K_inv"] @ (samples - mean)) + mean

    T1 = {m: load_task1_s1(m) for m in MICE}

    # ═══════════════ HARD GATES ═══════════════
    gates = {}
    m0 = "mice1"
    rt = 0
    tmpl = [r for r in range(R_T1) if r != rt]
    assert rt not in tmpl
    active, low, high, _ = active_partition(T1[m0][:, tmpl])
    gates["n_active"] = {}
    gates["n_lowsel"] = {}
    gates["n_highsel"] = {}
    for m in MICE:
        a, lo, hi, _ = active_partition(T1[m][:, tmpl])
        gates["n_active"][m] = int(len(a))
        gates["n_lowsel"][m] = int(len(lo))
        gates["n_highsel"][m] = int(len(hi))
    gates["disjoint"] = "PASS"

    # zero-state equivalence
    Q = T1[m0][:, rt]
    R = T1[m0][:, tmpl]
    w = unit_w(R)
    Cq = to_6bin(Q)
    Rb = to_6bin(R).mean(1)
    w6 = np.repeat(w[:, None], 6, axis=1)
    L0 = gain_ll(Cq.reshape(G_T1, -1), Rb.reshape(G_T1, -1), w6.reshape(-1))
    Ls = state_conditioned_gain_ll(Cq, Rb, w6, np.zeros((G_T1, Cq.shape[1])))
    err0 = float(np.max(np.abs((Ls - Ls.mean(1, keepdims=True)) - (L0 - L0.mean(1, keepdims=True)))))
    gates["zero_state_err"] = err0
    assert err0 < 1e-5, err0

    # scalar-shift invariance
    rng = np.random.default_rng(0)
    eta = rng.normal(size=(G_T1, Cq.shape[1])) * 0.1
    a = rng.normal(size=(G_T1, 1))
    L1 = state_conditioned_gain_ll(Cq, Rb, w6, eta)
    L2 = state_conditioned_gain_ll(Cq, Rb, w6, eta + a)
    err_s = float(np.max(np.abs((L1 - L1.mean(1, keepdims=True)) - (L2 - L2.mean(1, keepdims=True)))))
    gates["scalar_shift_invariance_err"] = err_s
    assert err_s < 1e-5, err_s

    # row-perm
    perm = np.random.default_rng(0).permutation(G_T1)
    M_te = monitor_features(Q, "M1_PreOnset_0_30ms", low, high, active)
    M_tr, Y_tr, _, _ = monitors_and_targets(T1[m0], tmpl, rt, low, high, active, "M1_PreOnset_0_30ms")
    M_tr_s, M_te_s, _, _ = standardize_fit(M_tr, M_te)
    W, _ = fit_monitor_eigh_ridge(M_tr_s, Y_tr[:, active], LAMS)
    eta_hat = np.zeros((G_T1, Cq.shape[1]))
    eta_hat[:, active] = M_te_s @ W
    eta_hat = eta_hat - eta_hat.mean(1, keepdims=True)

    def score_fn(Cq_, Mq_, bank):
        Mt = (Mq_ - M_tr.mean(0)) / np.maximum(M_tr.std(0), 1e-6)
        eh = np.zeros((len(Cq_), Cq_.shape[1]))
        eh[:, active] = Mt @ W
        eh = eh - eh.mean(1, keepdims=True)
        return state_conditioned_gain_ll(Cq_, bank, w6, eh)

    a = score_fn(Cq[perm], M_te[perm], Rb)
    b = score_fn(Cq, M_te, Rb)[perm]
    gates["row_perm_err"] = float(np.max(np.abs(a - b)))
    assert gates["row_perm_err"] < 1e-4, gates["row_perm_err"]

    # shuffled bank negctrl
    sh = np.random.default_rng(2).permutation(G_T1)
    Lneg = state_conditioned_gain_ll(Cq, Rb[sh], w6, np.zeros((G_T1, Cq.shape[1])))
    gates["NegCtrl_Top1_340"] = float((Lneg.argmax(1) == np.arange(G_T1)).mean() * 100)
    assert gates["NegCtrl_Top1_340"] <= 1.0

    # 2408-way negctrl quick
    Xtr = load_train_sess_seen(m0, "session1", ids)
    Qt = Xtr[:, 3]
    Rt = Xtr[:, :3]
    assert 3 not in (0, 1, 2)
    ww = unit_w(Rt)
    Cqt = to_6bin(Qt)
    Rbt = to_6bin(Rt).mean(1)
    w6t = np.repeat(ww[:, None], 6, axis=1)
    sh2 = np.random.default_rng(3).permutation(2408)
    Lneg2 = state_conditioned_gain_ll(Cqt, Rbt[sh2], w6t, np.zeros((2408, Cqt.shape[1])))
    gates["NegCtrl_Top1_2408"] = float((Lneg2.argmax(1) == np.arange(2408)).mean() * 100)
    assert gates["NegCtrl_Top1_2408"] <= 0.2

    print("\n## 1. Pre-Run Gates")
    print(f"disjoint={gates['disjoint']}, zero_state_err={gates['zero_state_err']:.2e}, "
          f"scalar_shift_invariance_err={gates['scalar_shift_invariance_err']:.2e}, "
          f"row_perm_err={gates['row_perm_err']:.2e}, NegCtrl_Top1={gates['NegCtrl_Top1_340']:.3f}%/"
          f"{gates['NegCtrl_Top1_2408']:.3f}%, n_active/low/high "
          f"m1={gates['n_active']['mice1']}/{gates['n_lowsel']['mice1']}/{gates['n_highsel']['mice1']} "
          f"m2={gates['n_active']['mice2']}/{gates['n_lowsel']['mice2']}/{gates['n_highsel']['mice2']}")

    # ═══════════════ STEP 0 ═══════════════
    holdouts = (0, 10)
    kinds = ("M1_PreOnset_0_30ms", "M2_LowSel_40_250ms", "M3_Combined", "M4_Oracle_LOO_AllOtherUnits")
    step0 = []
    m3_pass = {m: False for m in MICE}

    for m in MICE:
        for kind in kinds:
            acc = {k: [] for k in ("R2_total_top1", "R2_diff_top5", "R2_diff_vis_wmean", "std_eta_diff", "R2_stim_leak")}
            for rt in holdouts:
                tmpl = [r for r in range(R_T1) if r != rt]
                assert rt not in tmpl
                active, low, high, _ = active_partition(T1[m][:, tmpl])
                w_u = unit_w(T1[m][:, tmpl])
                M_tr, Y_tr, M_te, Y_te = monitors_and_targets(T1[m], tmpl, rt, low, high, active, kind)
                # target units
                if kind == "M1_PreOnset_0_30ms" or kind == "M4_Oracle_LOO_AllOtherUnits":
                    targ = active
                else:
                    targ = high
                M_tr_s, M_te_s, _, _ = standardize_fit(M_tr, M_te)
                W, lam = fit_monitor_eigh_ridge(M_tr_s, Y_tr[:, targ], LAMS)
                Yhat = M_te_s @ W
                Ytrue = Y_te[:, targ]
                # R2_total_top1 on raw (before diff) diagnostic: use total residual PC1 of Y_tr raw-ish → use Ytrue+mean restored? use undifferenced:
                # rebuild raw residual for diagnostic
                C = T1[m][:, tmpl, :, 20:125].sum(-1)
                mu = C.mean(1)
                y_raw_te = (T1[m][:, rt, :, 20:125].sum(-1) - mu) / (mu + 0.5)
                # fit also on raw for top1 PC diagnostic
                Y_tr_raw = []
                for j in range(len(tmpl)):
                    mu_j = (C.sum(1) - C[:, j]) / (len(tmpl) - 1.0)
                    Y_tr_raw.append((C[:, j] - mu_j) / (mu_j + 0.5))
                Y_tr_raw = np.stack(Y_tr_raw, 1).reshape(-1, C.shape[-1])[:, targ]
                Wr, _ = fit_monitor_eigh_ridge(M_tr_s, Y_tr_raw, LAMS)
                yhat_raw = M_te_s @ Wr
                acc["R2_total_top1"].append(pcs_r2(y_raw_te[:, targ], yhat_raw, k=1))
                acc["R2_diff_top5"].append(pcs_r2(Ytrue, Yhat, k=5))
                # vis wmean R2 per unit
                wu = w_u[targ]
                r2_u = np.array([r2_score(Ytrue[:, j], Yhat[:, j]) for j in range(len(targ))])
                acc["R2_diff_vis_wmean"].append(float(np.average(r2_u, weights=wu)))
                eta_full = np.zeros((G_T1, T1[m].shape[2]))
                eta_full[:, targ] = Yhat
                eta_diff = eta_full - eta_full.mean(1, keepdims=True)
                if kind in ("M2_LowSel_40_250ms", "M3_Combined"):
                    eta_diff[:, low] = 0.0
                acc["std_eta_diff"].append(float(np.sqrt((eta_diff[:, targ] ** 2).mean())))
                # stimulus leakage: predict glyph-mean of Y from M
                mu_glyph = Y_tr[:, targ].reshape(G_T1, len(tmpl), -1).mean(1)
                M_glyph = M_tr.reshape(G_T1, len(tmpl), -1).mean(1)
                Mg = (M_glyph - M_glyph.mean(0)) / np.maximum(M_glyph.std(0), 1e-6)
                Wg, _ = fit_monitor_eigh_ridge(Mg, mu_glyph, LAMS)
                acc["R2_stim_leak"].append(r2_score(mu_glyph, Mg @ Wg))
            row = dict(mouse=m, monitor_set=kind, **{k: float(np.mean(v)) for k, v in acc.items()})
            step0.append(row)
            if kind == "M3_Combined":
                m3_pass[m] = bool(row["R2_diff_top5"] >= 0.05 or row["R2_diff_vis_wmean"] >= 0.015)

    print("\n## 2. Step 0 NON-SCALAR Observability Table")
    print("mouse | monitor_set | R2_total_top1 | R2_diff_top5 | R2_diff_vis_wmean | std_eta_diff | R2_stim_leak")
    for row in step0:
        print(f"{row['mouse']} | {row['monitor_set']} | {row['R2_total_top1']:.4f} | {row['R2_diff_top5']:.4f} | "
              f"{row['R2_diff_vis_wmean']:.4f} | {row['std_eta_diff']:.4f} | {row['R2_stim_leak']:.4f}")

    early_kill = not (m3_pass["mice1"] or m3_pass["mice2"])  # spec: BOTH mice fail → kill
    # HARD: If M3 has R2_diff_top5 < 0.05 AND R2_diff_vis_wmean < 0.015 on BOTH mice → KILL
    early_kill = True
    for m in MICE:
        row = next(r for r in step0 if r["mouse"] == m and r["monitor_set"] == "M3_Combined")
        if row["R2_diff_top5"] >= 0.05 or row["R2_diff_vis_wmean"] >= 0.015:
            early_kill = False
    # also require leak check flag
    for row in step0:
        row["leak_flag"] = bool(row["R2_stim_leak"] > 0.02)

    wall = time.time() - t0
    if early_kill:
        verdict = "STEP0_NONSCALAR_STATE_UNOBSERVABLE_KILL"
        report = dict(experiment="EXP125_TL_FINAL", ALLOW_KAGGLE_SUBMIT=False, gates=gates, step0=step0,
                      step1=None, verdict=verdict, wall_s=wall, triggers=dict(BRAINSTATE_MONITOR_LIVE=False))
        (OUT / "REPORT_exp125_tl.json").write_text(json.dumps(clean(report), indent=1))
        print(f"\n## 4. Wall-Time & Verdict\nwall_s={wall:.2f}\nverdict={verdict}\nBRAINSTATE_MONITOR_LIVE=false")
        print(f"Wrote {OUT / 'REPORT_exp125_tl.json'}\nSTOP")
        return

    # ═══════════════ STEP 1 ═══════════════
    step1 = []

    def decode_row(L, util=None):
        ret = retrieval(L)
        post, pred = post_top1(L, 0.20, util)
        u = None if util is None else float(util[pred, np.arange(len(pred))].mean())
        return dict(**ret, postT1=post, util_OCF=u)

    # --- 1A: task1 19→1 ---
    for m in MICE:
        acc = {arm: [] for arm in ("Base_6bin_gain_ll", "L_state_M1", "L_state_M2", "L_state_M3", "Shuffled_Monitor_NegCtrl")}
        for rt in holdouts:
            tmpl = [r for r in range(R_T1) if r != rt]
            assert rt not in tmpl and len(tmpl) == 19
            active, low, high, _ = active_partition(T1[m][:, tmpl])
            w = unit_w(T1[m][:, tmpl])
            Cq = to_6bin(T1[m][:, rt])
            Rb = to_6bin(T1[m][:, tmpl]).mean(1)
            w6 = np.repeat(w[:, None], 6, axis=1)
            L_base = state_conditioned_gain_ll(Cq, Rb, w6, np.zeros((G_T1, Cq.shape[1])))
            acc["Base_6bin_gain_ll"].append(decode_row(L_base))

            for kind, arm in (("M1_PreOnset_0_30ms", "L_state_M1"), ("M2_LowSel_40_250ms", "L_state_M2"),
                              ("M3_Combined", "L_state_M3")):
                M_tr, Y_tr, M_te, _ = monitors_and_targets(T1[m], tmpl, rt, low, high, active, kind)
                targ = active if kind == "M1_PreOnset_0_30ms" else high
                M_tr_s, M_te_s, _, _ = standardize_fit(M_tr, M_te)
                W, _ = fit_monitor_eigh_ridge(M_tr_s, Y_tr[:, targ], LAMS)
                eta = np.zeros((G_T1, Cq.shape[1]))
                eta[:, targ] = M_te_s @ W
                eta = eta - eta.mean(1, keepdims=True)
                eta = np.clip(eta, -1.0, 1.0)
                if kind != "M1_PreOnset_0_30ms":
                    eta[:, low] = 0.0
                L = state_conditioned_gain_ll(Cq, Rb, w6, eta)
                acc[arm].append(decode_row(L))
                if arm == "L_state_M3":
                    # shuffled monitor negctrl
                    Msh = M_te_s[np.random.default_rng(7).permutation(G_T1)]
                    eta_s = np.zeros((G_T1, Cq.shape[1]))
                    eta_s[:, targ] = Msh @ W
                    eta_s = np.clip(eta_s - eta_s.mean(1, keepdims=True), -1.0, 1.0)
                    eta_s[:, low] = 0.0
                    acc["Shuffled_Monitor_NegCtrl"].append(decode_row(state_conditioned_gain_ll(Cq, Rb, w6, eta_s)))

        base_post = float(np.mean([x["postT1"] for x in acc["Base_6bin_gain_ll"]]))
        for arm, xs in acc.items():
            row = dict(benchmark="task1_s1_19to1_340", mouse=m, arm=arm,
                       preT1=float(np.mean([x["preT1"] for x in xs])),
                       R20=float(np.mean([x["R20"] for x in xs])),
                       postT1=float(np.mean([x["postT1"] for x in xs])),
                       util_OCF=None)
            row["delta_postT1"] = row["postT1"] - base_post
            step1.append(row)

    # --- 1B: Fold-0 s1..s3 pooled → s1 rep3 (EXP114 raw/Y9 cache parity) ---
    train_reps = [0, 1, 2]
    assert 3 not in train_reps
    zraw = np.load(ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz")
    zy9 = np.load(ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz")
    # 2 ms s1 only for stimulus-free monitors (0–30 ms needs 2 ms bins)
    X1_2ms = {m: load_train_sess_seen(m, "session1", ids) for m in MICE}

    def regs6_one(raw25):
        profile = raw25.reshape(-1, raw25.shape[2], 25).mean(0)
        reg, _ = time_bank(raw25, profile)
        return reg.reshape(*raw25.shape[:2], raw25.shape[2], 6)

    for m in MICE:
        raw10 = [zraw[f"{m}_s{s}"] for s in range(4)]  # (2408,4,U,25) — need s3 present for bank parity
        assert raw10[0].shape[0] == 2408 and raw10[0].shape[1] == 4
        R6s = [regs6_one(raw10[s]) for s in range(3)]
        Y9s = [zy9[f"{m}_s{s}"] for s in range(4)]
        sw = zy9[f"{m}_sqrt_w"].astype(np.float64)
        U = raw10[0].shape[2]
        # pooled KRR templates from s1..s3 × reps 0..2
        emp6 = np.mean([R6s[s][:, train_reps].mean(1).reshape(2408, -1) for s in range(3)], 0)
        Tp = np.maximum(krr_templates(np.maximum(emp6, 0.01)), 0.01)
        emp9 = np.mean([(Y9s[s][:, train_reps].mean(1) * sw.reshape(1, -1, 9)).reshape(2408, -1)
                        for s in range(3)], 0)
        T9 = krr_templates(emp9)
        Q6 = R6s[0][:, 3].reshape(2408, -1)
        Q9 = (Y9s[0][:, 3] * sw.reshape(1, -1, 9)).reshape(2408, -1)
        # reliability weights from s1 train reps (2 ms → matches unit_w API)
        ww = unit_w(X1_2ms[m][:, train_reps])
        assert ww.shape == (U,)
        w6 = np.repeat(ww, 6)
        Lp = gain_ll(Q6, Tp, w6)
        res = []
        for s in range(3):
            Y = (Y9s[s][:, train_reps] * sw.reshape(1, 1, -1, 9)).reshape(2408, 3, -1)
            res.append((Y - Y.mean(1, keepdims=True)).reshape(-1, Y.shape[-1]))
        res = np.concatenate(res, 0)
        C = res.T @ res / len(res)
        C = 0.6 * C + 0.4 * np.diag(np.diag(C)) + 0.03 * np.mean(np.diag(C)) * np.eye(len(C))
        A = np.linalg.inv(C)
        Lq = (Q9 - Q9.mean(0)) @ A @ (T9 - T9.mean(0)).T
        L_dual = add_evidence(Lp, Lq, 1.0)
        ret_dual = decode_row(L_dual, util)
        assert ret_dual["R100"] >= (40.0 if m == "mice1" else 30.0), (m, ret_dual)

        # Base 6bin pooled KRR on 2 ms s1 query; templates pooled from s1..s3 via 10 ms→6win regs
        Cq = to_6bin(X1_2ms[m][:, 3])
        # Build 6-bin rates from 2 ms s1 train + 10 ms→2ms-equivalent pooled: use regs6 flattened
        Rb = np.mean([R6s[s][:, train_reps].mean(1) for s in range(3)], 0)  # (2408,U,6)
        Rb_krr = krr_templates(Rb.reshape(2408, -1)).reshape(2408, U, 6)
        Rb_krr = np.maximum(Rb_krr, 0.01)
        # Align Cq units to same U; to_6bin on 2ms matches U
        assert Cq.shape[1] == U
        w6u = np.repeat(ww[:, None], 6, axis=1)
        # Note: Cq is 2ms-edge 6bin; Rb is time_bank 6win — both (U,6) profiled the same gain_ll path
        L_base6 = state_conditioned_gain_ll(Cq, Rb_krr, w6u, np.zeros((2408, U)))
        base6 = decode_row(L_base6, util)
        step1.append(dict(benchmark="fold0_s1_pooled_2408", mouse=m, arm="Base_6bin_pooled_KRR", **base6,
                          delta_postT1=0.0, delta_util=0.0))
        step1.append(dict(benchmark="fold0_s1_pooled_2408", mouse=m, arm="Base_KRR_Dual_pooled", **ret_dual,
                          delta_postT1=0.0, delta_util=0.0))

        X1 = X1_2ms[m]
        active, low, high, _ = active_partition(X1[:, train_reps])
        for kind, arm in (("M1_PreOnset_0_30ms", "L_state_6bin_pooled_KRR_M1"),
                          ("M3_Combined", "L_state_6bin_pooled_KRR_M3")):
            M_tr, Y_tr, M_te, _ = monitors_and_targets(X1, train_reps, 3, low, high, active, kind)
            targ = active if kind.startswith("M1") else high
            M_tr_s, M_te_s, _, _ = standardize_fit(M_tr, M_te)
            W, _ = fit_monitor_eigh_ridge(M_tr_s, Y_tr[:, targ], LAMS)
            eta = np.zeros((2408, U))
            eta[:, targ] = M_te_s @ W
            eta = np.clip(eta - eta.mean(1, keepdims=True), -1.0, 1.0)
            if not kind.startswith("M1"):
                eta[:, low] = 0.0
            L = state_conditioned_gain_ll(Cq, Rb_krr, w6u, eta)
            sc = decode_row(L, util)
            step1.append(dict(benchmark="fold0_s1_pooled_2408", mouse=m, arm=arm, **sc,
                              delta_postT1=sc["postT1"] - base6["postT1"],
                              delta_util=sc["util_OCF"] - base6["util_OCF"]))

        # StateCond Dual: L_state_6bin + linear conditional q - M@W on 9U inside Σ⁻¹
        M_tr3, Y_tr3, M_te3, _ = monitors_and_targets(X1, train_reps, 3, low, high, active, "M3_Combined")
        Qtr, Mtr = [], []
        for r in train_reps:
            assert 3 not in train_reps
            Mtr.append(monitor_features(X1[:, r], "M3_Combined", low, high, active))
            Y9_r = (Y9s[0][:, r] * sw.reshape(1, -1, 9)).reshape(2408, -1)
            Qtr.append(Y9_r - T9)
        Mtr_s, Mte_s, _, _ = standardize_fit(np.concatenate(Mtr, 0), M_te3)
        Wlin, _ = fit_monitor_eigh_ridge(Mtr_s, np.concatenate(Qtr, 0), LAMS)
        Q9_cond = Q9 - (Mte_s @ Wlin)
        Lq_c = (Q9_cond - Q9_cond.mean(0)) @ A @ (T9 - T9.mean(0)).T
        M_tr3s, M_te3s, _, _ = standardize_fit(M_tr3, M_te3)
        W3, _ = fit_monitor_eigh_ridge(M_tr3s, Y_tr3[:, high], LAMS)
        eta = np.zeros((2408, U))
        eta[:, high] = M_te3s @ W3
        eta = np.clip(eta - eta.mean(1, keepdims=True), -1.0, 1.0)
        eta[:, low] = 0.0
        Lp_s = state_conditioned_gain_ll(Cq, Rb_krr, w6u, eta)
        L_sdual = add_evidence(Lp_s, Lq_c, 1.0)
        sc = decode_row(L_sdual, util)
        step1.append(dict(benchmark="fold0_s1_pooled_2408", mouse=m, arm="StateCond_Base_KRR_Dual_pooled", **sc,
                          delta_postT1=sc["postT1"] - ret_dual["postT1"],
                          delta_util=sc["util_OCF"] - ret_dual["util_OCF"]))

    print("\n## 3. Step 1 Standalone Decoding Table")
    print("benchmark | arm | m1 preT1/R20orR100/postT1/util | m2 ... | Δ_vs_base")
    # pivot
    arms_t1 = ["Base_6bin_gain_ll", "L_state_M1", "L_state_M2", "L_state_M3", "Shuffled_Monitor_NegCtrl"]
    for arm in arms_t1:
        m1 = next(r for r in step1 if r["benchmark"].startswith("task1") and r["mouse"] == "mice1" and r["arm"] == arm)
        m2 = next(r for r in step1 if r["benchmark"].startswith("task1") and r["mouse"] == "mice2" and r["arm"] == arm)
        print(f"task1_19to1 | {arm} | {m1['preT1']:.2f}/{m1['R20']:.2f}/{m1['postT1']:.2f}/- | "
              f"{m2['preT1']:.2f}/{m2['R20']:.2f}/{m2['postT1']:.2f}/- | "
              f"Δpost {0.5*(m1['delta_postT1']+m2['delta_postT1']):+.2f}")
    arms_t3 = sorted({r["arm"] for r in step1 if r["benchmark"].startswith("fold0")})
    for arm in arms_t3:
        m1 = next(r for r in step1 if r["benchmark"].startswith("fold0") and r["mouse"] == "mice1" and r["arm"] == arm)
        m2 = next(r for r in step1 if r["benchmark"].startswith("fold0") and r["mouse"] == "mice2" and r["arm"] == arm)
        dpost = 0.5 * (m1.get("delta_postT1", 0) + m2.get("delta_postT1", 0))
        dutil = 0.5 * ((m1.get("delta_util") or 0) + (m2.get("delta_util") or 0))
        print(f"fold0_s1 | {arm} | {m1['preT1']:.2f}/{m1['R100']:.2f}/{m1['postT1']:.2f}/{m1['util_OCF']:.3f} | "
              f"{m2['preT1']:.2f}/{m2['R100']:.2f}/{m2['postT1']:.2f}/{m2['util_OCF']:.3f} | "
              f"Δpost {dpost:+.2f} Δutil {dutil:+.3f}")

    # verdict
    def mean_delta(arm_t1, arm_t3_util):
        d1 = np.mean([r["delta_postT1"] for r in step1 if r["benchmark"].startswith("task1") and r["arm"] == arm_t1])
        rows = [r for r in step1 if r["benchmark"].startswith("fold0") and r["arm"] == arm_t3_util]
        du = np.mean([r["delta_util"] for r in rows]) if rows else -np.inf
        return float(d1), float(du)

    live = False
    for mon, arm1, arm3 in (("M3", "L_state_M3", "L_state_6bin_pooled_KRR_M3"),
                            ("M1", "L_state_M1", "L_state_6bin_pooled_KRR_M1")):
        dpost, dutil = mean_delta(arm1, arm3)
        shuf = np.mean([r["delta_postT1"] for r in step1 if r["arm"] == "Shuffled_Monitor_NegCtrl"])
        if dpost >= 2.0 and dutil >= 0.50 and shuf <= 0.0:
            live = True
    verdict = "BRAINSTATE_MONITOR_LIVE" if live else "KILL"
    wall = time.time() - t0
    report = dict(experiment="EXP125_TL_FINAL", ALLOW_KAGGLE_SUBMIT=False, gates=gates, step0=step0, step1=step1,
                  verdict=verdict, wall_s=wall, triggers=dict(BRAINSTATE_MONITOR_LIVE=live))
    (OUT / "REPORT_exp125_tl.json").write_text(json.dumps(clean(report), indent=1))
    print(f"\n## 4. Wall-Time & Verdict\nwall_s={wall:.2f}\nverdict={verdict}\nBRAINSTATE_MONITOR_LIVE={live}")
    print(f"Wrote {OUT / 'REPORT_exp125_tl.json'}\nSTOP")


if __name__ == "__main__":
    main()
