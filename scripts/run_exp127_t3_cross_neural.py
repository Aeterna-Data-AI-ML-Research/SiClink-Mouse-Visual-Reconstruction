#!/usr/bin/env python3
"""EXP127_T3_CROSS_NEURAL_TRANSLATOR_V2 — standalone Fold-0 Task 3 (local CPU, $0).

ALLOW_KAGGLE_SUBMIT=False. ZERO exp70/exp69 blending. ZERO hybrid_S.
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

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scipy.ndimage import gaussian_filter

from scripts.exp32_expected_ocf import posterior
from scripts.exp40_portable import corrected_utility
from siclink.exp28_krr_assign.features import glyph_features, sqdist
from siclink.exp127_t3_cross_neural.gaussian import (
    channel_noise_var,
    eb_shrink,
    fit_sigma_inv,
    gaussian_ll,
)
from siclink.exp127_t3_cross_neural.logo import combine_kernels, dual_logo_ridge, unit_trace_gram
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z

OUT = ROOT / "runs/exp127_t3_cross_neural"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp127_t3_cross_neural"
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
SESS_IDX = {"session1": 0, "session2": 1, "session3": 2, "session4": 3}
EXP70_ANCHOR = dict(mean=22.520, mice1=24.380, mice2=20.659)
INNER_REPS = (0, 1, 2)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e127] {msg}", flush=True)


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


def rich_features(bank: np.ndarray) -> np.ndarray:
    """Exact prepare_stimuli / run_exp32_overnight.rich_features (inline, no sklearn)."""
    bank = np.asarray(bank, np.float32)
    coarse = gaussian_filter(bank, (0, 4, 4))[:, 4::8, 4::8].reshape(len(bank), -1)
    out = [glyph_features(bank), coarse]
    xx, xy, yy = [gaussian_filter(bank, (0, 4, 4), order=order) for order in ((0, 2, 0), (0, 1, 1), (0, 0, 2))]
    for a in np.arange(4) * np.pi / 4:
        c, s = np.cos(a), np.sin(a)
        v = c * c * xx + 2 * s * c * xy + s * s * yy
        out.append(gaussian_filter(v * v, (0, 6, 6))[:, 4::8, 4::8].reshape(len(bank), -1))
    return np.concatenate(out, axis=1)


def visual_K_tt(known_pix: np.ndarray) -> np.ndarray:
    """Unit-trace K_tt matching prepare_stimuli RBF on rich_features (known block only)."""
    f = rich_features(known_pix.astype("f") / 255.0)
    f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    d = sqdist(f, f)
    gamma = 1.0 / (2.0 * np.median(d))
    K = np.exp(-gamma * d).astype(np.float64)
    return K / max(float(np.trace(K)), 1e-12)


def corr_col(a, b):
    a = np.asarray(a, np.float64) - np.asarray(a, np.float64).mean(0)
    b = np.asarray(b, np.float64) - np.asarray(b, np.float64).mean(0)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12
    out = np.zeros(a.shape[1])
    m = den > 1e-12
    out[m] = (a[:, m] * b[:, m]).sum(0) / den[m]
    return out


def fev_wmean(y_hat, y_true, r2, active):
    rho4 = np.where(r2 > -0.999, 2 * r2 / (1 + r2), 0.0)
    r = corr_col(y_hat, y_true)
    fev = np.zeros_like(r)
    fev[active] = (r[active] ** 2) / np.maximum(rho4[active], 1e-8)
    w = np.where(active, np.maximum(rho4, 0), 0.0)
    w = w / max(w.sum(), 1e-12)
    return float((fev * w).sum()), float(np.median(fev[active])), float(
        np.average(r[active], weights=np.maximum(rho4[active], 1e-8))
    )


def r_split_channels(Y: np.ndarray) -> np.ndarray:
    G, R, D = Y.shape
    h = max(R // 2, 1)
    a = Y[:, :h].mean(1)
    b = Y[:, h : h + h].mean(1) if R >= 2 else a
    return np.clip(corr_col(a, b), 0.0, 1.0)


def flatten_UD(Y_U9: np.ndarray) -> np.ndarray:
    if Y_U9.ndim == 4:
        G, R, U, T = Y_U9.shape
        return Y_U9.reshape(G, R, U * T)
    G, U, T = Y_U9.shape
    return Y_U9.reshape(G, U * T)


def zscore_session(Y: np.ndarray, fit_reps: list[int]) -> np.ndarray:
    Yf = flatten_UD(Y)
    mu = Yf[:, fit_reps].mean((0, 1))
    sd = np.maximum(Yf[:, fit_reps].std((0, 1)), 1e-3)
    return ((Yf - mu) / sd).astype(np.float64)


def print_core_code():
    print("=" * 88)
    print("CORE (i) Dual Multi-Kernel closed-form LOGO Ridge")
    print("=" * 88)
    src1 = """def dual_logo_ridge(K, Y, lam):
    A = K + lam * I
    H = K @ solve(A, I)                    # dual hat matrix
    d = clip(diag(H), 0, 1-1e-8)
    return (H @ Y - d[:,None]*Y) / (1 - d[:,None])   # LOGO Ŷ
# K = w_sm*K_same + w_om*K_other + w_vis*K_visual   (unit-trace Grams)"""
    print(src1)
    assert len(src1.splitlines()) <= 40
    print("=" * 88)
    print("CORE (ii) Bessel Σ⁻¹ + Per-Channel EB + Gaussian LL")
    print("=" * 88)
    src2 = """e = (Y - emp[:,None]) * sqrt(R/(R-1))     # Bessel residuals
LW = LedoitWolf(assume_centered=True).fit(e.reshape(-1,D))
Sigma_inv = inv(LW.covariance_); assert eigvalsh(Sigma).min() > 0
tau2 = clip(mean((emp-prior)**2) - sigma2/R, 1e-4, None)
w = (R*tau2) / (R*tau2 + kappa*sigma2)
mu = w*emp + (1-w)*prior
L = Q @ (mu @ Sigma_inv).T - 0.5 * (mu*(mu@Sigma_inv)).sum(1)"""
    print(src2)
    assert len(src2.splitlines()) <= 40
    print("=" * 88)
    print("CORE (iii) Inner LORO tuning (reps {0,1,2} only; NEVER touch rep 3)")
    print("=" * 88)
    src3 = """for hold in {0,1,2}:          # inner LORO
    fit_reps = [r for r in {0,1,2} if r != hold]
    assert 3 not in fit_reps and hold not in fit_reps
    # fit kernels/λ/κ/τ/Σ on fit_reps; score held-out repeat `hold`
best = argmax mean_utility over grid; lock for outer rep-3 eval"""
    print(src3)
    assert len(src3.splitlines()) <= 40


def unit_tests():
    rng = np.random.default_rng(127)
    n, p, d = 200, 400, 50
    X = rng.normal(size=(n, p))
    Y = rng.normal(size=(n, d))
    K = unit_trace_gram(X)
    lam = 1.0
    Y_logo = dual_logo_ridge(K, Y, lam)
    rows = rng.choice(n, size=10, replace=False)
    for i in rows:
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        K_tr = K[np.ix_(mask, mask)]
        Y_tr = Y[mask]
        alpha = np.linalg.solve(K_tr + lam * np.eye(n - 1), Y_tr)
        pred_i = K[i, mask] @ alpha
        assert np.allclose(pred_i, Y_logo[i], atol=1e-5), (i, np.max(np.abs(pred_i - Y_logo[i])))
    log("UNIT1 Dual LOGO exactness PASS")

    perm = rng.permutation(n)
    Y_logo_p = dual_logo_ridge(K[np.ix_(perm, perm)], Y[perm], lam)
    assert np.allclose(Y_logo_p, Y_logo[perm], atol=1e-5)
    log("UNIT2 Glyph-order invariance PASS")

    G, D = 80, 32
    Q = rng.normal(size=(G, D))
    T = rng.normal(size=(G, D))
    Sinv = np.eye(D)

    def score_fn(q, t):
        return gaussian_ll(q, t, Sinv)

    perm = np.random.default_rng(0).permutation(G)
    assert np.allclose(score_fn(Q[perm], T), score_fn(Q, T)[perm], atol=1e-4)
    tau = 0.20
    assert np.allclose(posterior(score_fn(Q[perm], T), tau), posterior(score_fn(Q, T), tau)[perm], atol=1e-4)
    log("UNIT3 Row-permutation invariance PASS")
    return True


def build_source_kernel(Y_src: np.ndarray, fit_reps: list[int]) -> np.ndarray:
    assert 3 not in fit_reps
    Yf = Y_src[:, fit_reps]
    r = r_split_channels(Yf)
    w = np.sqrt(np.clip(r, 0.0, 1.0))
    X = Yf.mean(1) * w[None, :]
    return unit_trace_gram(X)


def prior_from_kernel(K: np.ndarray, Y_tgt_fit: np.ndarray, lam: float) -> np.ndarray:
    return dual_logo_ridge(K, Y_tgt_fit, lam)


def sinkhorn_max_marg_err(P: np.ndarray) -> float:
    return float(max(np.max(np.abs(P.sum(1) - 1)), np.max(np.abs(P.sum(0) - P.sum(0).mean()))))


def retrieval_pack(L, util, tau, ids):
    order = np.argsort(-L, 1)
    y = np.arange(len(L))
    pre_top1 = float((order[:, 0] == y).mean() * 100)
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred_loc = (P @ util.T).argmax(1)
    post_top1 = float((pred_loc == y).mean() * 100)
    p_order = np.argsort(-P, 1)
    post_r20 = float((p_order[:, :20] == y[:, None]).any(1).mean() * 100)
    post_r100 = float((p_order[:, :100] == y[:, None]).any(1).mean() * 100)
    u_ocf = float(util[pred_loc, y].mean())
    return dict(
        pre_Top1=pre_top1,
        post_Top1=post_top1,
        post_R20=post_r20,
        post_R100=post_r100,
        unique_preds=int(len(np.unique(pred_loc))),
        unique_frac=float(len(np.unique(pred_loc)) / len(L)),
        med_row_std=float(np.median(P.std(1))),
        locked_tau=float(tau),
        utility_OCF=u_ocf,
        max_marg_err=sinkhorn_max_marg_err(P),
        pred_ids=ids[pred_loc],
        P=P,
        L=L,
    )


def main():
    t0 = time.time()
    print_core_code()
    unit_tests()

    # ── Fold-0 parity (ids recovered from exp70 truth; matches make_fold_splits seed=0) ──
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    ids = np.load(CACHE / "ids_f0.npy")
    if ids.shape != (2408,):
        z1 = np.load(ROOT / "runs/exp70_union_reranker/f0_mice1.npz")
        ids = np.asarray(z1["truth"][:2408], np.int64)
        np.save(CACHE / "ids_f0.npy", ids)
    train_sessions = ["session1", "session2", "session3"]
    heldout = "session4"
    assert len(ids) == 2408
    assert set(train_sessions).isdisjoint({heldout})
    assert 3 not in INNER_REPS
    # unseen = complement
    unseen = np.setdiff1d(np.arange(len(img)), ids)
    assert len(unseen) == 340
    log(f"Fold-0 parity: train={train_sessions} heldout={heldout} |ids|={len(ids)}")

    # visual kernel (cache)
    kpath = CACHE / "K_vis_f0.npy"
    if kpath.exists():
        K_vis = np.load(kpath)
        log(f"loaded K_vis from cache tr={np.trace(K_vis):.4f}")
    else:
        log("building visual K_tt via prepare_stimuli-parity rich_features…")
        K_vis = visual_K_tt(pix[ids])
        np.save(kpath, K_vis)
        log(f"K_vis saved tr={np.trace(K_vis):.4f}")
    assert K_vis.shape == (2408, 2408)
    assert abs(float(np.trace(K_vis)) - 1.0) < 1e-6

    # utility (exp43 corrected) — NEVER hybrid_S
    u_raw = np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy")
    zc = np.load(ROOT / "runs/exp43_matrix_completion/correction_f0.npz")
    util = np.asarray(corrected_utility(u_raw, dict(zc)), np.float64)
    assert util.shape == (2408, 2408)
    assert "hybrid" not in str(ROOT / "runs/exp40_expected_utility/utility_f0.npy").lower()

    # Y9 per mouse/session — z-score on reps {0,1,2}
    zy9 = np.load(ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz")
    Y = {}
    for m in MICE:
        Y[m] = {}
        for sname in ("session1", "session2", "session3", "session4"):
            si = SESS_IDX[sname]
            raw = zy9[f"{m}_s{si}"]
            assert raw.shape[0] == 2408
            Y[m][sname] = zscore_session(raw, list(INNER_REPS))

    rng_nc = np.random.default_rng(127)

    # ── UNIT 4: shuffled-glyph NegCtrl ──
    s0 = train_sessions[0]
    Y_tgt = Y["mice1"][s0]
    fit_reps = [0, 1]
    hold = 2
    Emp = Y_tgt[:, fit_reps].mean(1)
    Y_om = Y["mice2"][s0][:, fit_reps].mean(1)
    perm_g = rng_nc.permutation(2408)
    K_shuf = unit_trace_gram(Y_om[perm_g])
    prior_shuf = prior_from_kernel(K_shuf, Emp, lam=1.0)
    y3 = Y_tgt[:, hold]
    r2 = r_split_channels(Y_tgt[:, fit_reps])
    active = r2 >= 0.05
    fev_s, _, _ = fev_wmean(prior_shuf, y3, r2, active)
    assert fev_s <= 0.01, fev_s
    sig = fit_sigma_inv(Y_tgt[:, fit_reps])
    L_s = gaussian_ll(y3, prior_shuf, sig["Sigma_inv"])
    pack_s = retrieval_pack(L_s, util, 0.20, ids)
    assert pack_s["pre_Top1"] < 0.2, pack_s["pre_Top1"]
    assert pack_s["utility_OCF"] <= 15.0, pack_s["utility_OCF"]
    log(f"UNIT4 Shuffled NegCtrl PASS FEV={fev_s:.4f} preT1={pack_s['pre_Top1']:.3f} util={pack_s['utility_OCF']:.2f}")

    # ═══════════════ STAGE 0 ═══════════════
    log("Stage 0: held-out rep3 FEV/MSE/r audit")
    arms0 = (
        "Emp3_SameSession",
        "Visual_KRR_Y9_LOGO",
        "CrossNeural_SameMouse_LOGO",
        "CrossNeural_OtherMouse_LOGO",
        "CrossNeural_BothMice_LOGO",
        "MultiKernel_CrossNeural_Plus_Visual_LOGO",
        "NegCtrl_Shuffled",
    )
    stage0 = []
    lam0 = 1.0
    for m in MICE:
        other = "mice2" if m == "mice1" else "mice1"
        for sname in train_sessions:
            Yt = Y[m][sname]
            Emp3 = Yt[:, list(INNER_REPS)].mean(1)
            y_hold = Yt[:, 3]
            r2 = r_split_channels(Yt[:, list(INNER_REPS)])
            active = r2 >= 0.05
            same_ks = [build_source_kernel(Y[m][s2], list(INNER_REPS)) for s2 in train_sessions if s2 != sname]
            K_sm = np.mean(same_ks, 0)
            K_om = np.mean([build_source_kernel(Y[other][s2], list(INNER_REPS)) for s2 in train_sessions], 0)
            preds = {
                "Emp3_SameSession": Emp3,
                "Visual_KRR_Y9_LOGO": prior_from_kernel(K_vis, Emp3, lam0),
                "CrossNeural_SameMouse_LOGO": prior_from_kernel(K_sm, Emp3, lam0),
                "CrossNeural_OtherMouse_LOGO": prior_from_kernel(K_om, Emp3, lam0),
                "CrossNeural_BothMice_LOGO": prior_from_kernel(0.5 * K_sm + 0.5 * K_om, Emp3, lam0),
                "MultiKernel_CrossNeural_Plus_Visual_LOGO": prior_from_kernel(
                    combine_kernels({"sm": 0.4, "om": 0.4, "vis": 0.2}, {"sm": K_sm, "om": K_om, "vis": K_vis}),
                    Emp3,
                    lam0,
                ),
                "NegCtrl_Shuffled": prior_from_kernel(
                    unit_trace_gram(Y[other][sname][:, list(INNER_REPS)].mean(1)[rng_nc.permutation(2408)]),
                    Emp3,
                    lam0,
                ),
            }
            for arm, mu in preds.items():
                fev, med, r = fev_wmean(mu, y_hold, r2, active)
                mse = float(((mu - y_hold) ** 2).mean())
                stage0.append(dict(mouse=m, session=sname, arm=arm, FEV=fev, FEV_med=med, r=r, MSE=mse))
                if arm == "NegCtrl_Shuffled":
                    assert fev <= 0.01, (m, sname, fev)
            log(f"  Stage0 {m}/{sname} Emp3_FEV={preds and stage0[-7]['FEV']:.3f} Vis={stage0[-6]['FEV']:.3f} CN={stage0[-3]['FEV']:.3f}")

    # ═══════════════ Precompute LORO caches ═══════════════
    log("Precompute kernels / Sigma / Emp for LORO + outer")
    # key: (mouse, session, fit_reps_tuple) -> dict
    sig_cache = {}
    kern_cache = {}  # (mouse, session, fit_reps_tuple) -> K_source for that session as source

    def fit_key(reps):
        return tuple(sorted(reps))

    for m in MICE:
        for sname in train_sessions:
            for hold in list(INNER_REPS) + [None]:
                if hold is None:
                    fr = list(INNER_REPS)
                else:
                    fr = [r for r in INNER_REPS if r != hold]
                fk = fit_key(fr)
                sk = (m, sname, fk)
                if sk not in sig_cache:
                    Yt = Y[m][sname]
                    assert 3 not in fr
                    sig_cache[sk] = dict(
                        emp=Yt[:, fr].mean(1),
                        sigma2=channel_noise_var(Yt[:, fr]),
                        **{k: v for k, v in fit_sigma_inv(Yt[:, fr]).items() if k != "emp"},
                        Q_hold=None if hold is None else Yt[:, hold],
                        Q_outer=Yt[:, 3],
                    )
                    log(f"  Sigma {m}/{sname}/R={len(fr)} α_LW={sig_cache[sk]['alpha_LW']:.3f} min_eig={sig_cache[sk]['min_eig']:.2e}")
                if sk not in kern_cache:
                    kern_cache[sk] = build_source_kernel(Y[m][sname], fr)

    def K_sm_om(m, sname, fr):
        other = "mice2" if m == "mice1" else "mice1"
        fk = fit_key(fr)
        same = [kern_cache[(m, s2, fk)] for s2 in train_sessions if s2 != sname]
        K_sm = np.mean(same, 0)
        K_om = np.mean([kern_cache[(other, s2, fk)] for s2 in train_sessions], 0)
        return K_sm, K_om

    # ═══════════════ Inner LORO tune ═══════════════
    log("Inner LORO hyperparameter lock (reps {0,1,2} only)")
    weight_grid = [
        {"sm": 0.5, "om": 0.5, "vis": 0.0},
        {"sm": 0.4, "om": 0.4, "vis": 0.2},
        {"sm": 0.3, "om": 0.3, "vis": 0.4},
        {"sm": 0.6, "om": 0.2, "vis": 0.2},
        {"sm": 0.2, "om": 0.6, "vis": 0.2},
    ]
    lam_grid = [0.3, 1.0, 3.0, 10.0]
    kappa_grid = [0.5, 1.0, 2.0]
    tau_grid = [0.15, 0.20, 0.25, 0.30]

    # prior cache: (arm_kind, w_key, lam, m, sname, hold) -> prior
    prior_cache = {}

    def w_key(w):
        return (round(w.get("sm", 0), 3), round(w.get("om", 0), 3), round(w.get("vis", 0), 3))

    def get_prior(arm_kind, wcfg, lam, m, sname, hold):
        fr = [r for r in INNER_REPS if r != hold]
        key = (arm_kind, w_key(wcfg), float(lam), m, sname, hold)
        if key in prior_cache:
            return prior_cache[key]
        emp = sig_cache[(m, sname, fit_key(fr))]["emp"]
        K_sm, K_om = K_sm_om(m, sname, fr)
        if arm_kind == "B":
            K = K_vis
        elif arm_kind == "D":
            K = combine_kernels({"sm": 0.5, "om": 0.5, "vis": 0.0}, {"sm": K_sm, "om": K_om, "vis": K_vis})
        else:
            K = combine_kernels(wcfg, {"sm": K_sm, "om": K_om, "vis": K_vis})
        prior = prior_from_kernel(K, emp, lam)
        prior_cache[key] = prior
        return prior

    def eval_loro(wcfg, lam, kappa, tau, arm_kind):
        scores = []
        for m in MICE:
            for sname in train_sessions:
                for hold in INNER_REPS:
                    fr = [r for r in INNER_REPS if r != hold]
                    assert 3 not in fr and hold not in fr
                    sk = (m, sname, fit_key(fr))
                    sc = sig_cache[sk]
                    prior = get_prior(arm_kind, wcfg, lam, m, sname, hold)
                    mu = eb_shrink(sc["emp"], prior, sc["sigma2"], R=len(fr), kappa=kappa)
                    L = gaussian_ll(sc["Q_hold"], mu, sc["Sigma_inv"])
                    pack = retrieval_pack(L, util, tau, ids)
                    scores.append(pack["utility_OCF"])
        return float(np.mean(scores))

    def lock_arm(arm_kind, w_list):
        # Stage A: lock (w, lam) at kappa=1, tau=0.20 (all on inner LORO only)
        best_wl, score_wl = None, -1e9
        for wcfg in w_list:
            for lam in lam_grid:
                sc = eval_loro(wcfg, lam, 1.0, 0.20, arm_kind)
                if sc > score_wl:
                    score_wl, best_wl = sc, dict(w=dict(wcfg), lam=lam)
            log(f"  LORO {arm_kind} wl-best util={score_wl:.3f} after w={wcfg}")
        # Stage B: lock (kappa, tau) at locked (w, lam)
        best, score = None, -1e9
        for kappa in kappa_grid:
            for tau in tau_grid:
                sc = eval_loro(best_wl["w"], best_wl["lam"], kappa, tau, arm_kind)
                if sc > score:
                    score, best = sc, dict(lam=best_wl["lam"], kappa=kappa, tau=tau, w=dict(best_wl["w"]))
        log(f"  LORO {arm_kind} final util={score:.3f} {best}")
        return best, score

    best_B, score_B = lock_arm("B", [{"sm": 0.0, "om": 0.0, "vis": 1.0}])
    log(f"LORO lock B util={score_B:.3f} {best_B}")
    best_D, score_D = lock_arm("D", [{"sm": 0.5, "om": 0.5, "vis": 0.0}])
    log(f"LORO lock D util={score_D:.3f} {best_D}")
    best_E, score_E = lock_arm("E", weight_grid)
    log(f"LORO lock E util={score_E:.3f} {best_E}")

    if score_E >= score_D:
        best_cn_name, best_cn, score_cn = "E_EB_Emp3_Plus_MultiKernel_All", best_E, score_E
    else:
        best_cn_name, best_cn, score_cn = "D_EB_Emp3_Plus_CrossNeural", best_D, score_D
    log(f"Inner-picked CrossNeural arm={best_cn_name} util={score_cn:.3f}")

    def boundary_hit(lock):
        return dict(
            lam=lock["lam"] in (lam_grid[0], lam_grid[-1]),
            kappa=lock["kappa"] in (kappa_grid[0], kappa_grid[-1]),
            tau=lock["tau"] in (tau_grid[0], tau_grid[-1]),
        )

    # ═══════════════ STAGE 1 outer rep3 ═══════════════
    log("Stage 1: standalone Fold-0 diagnostics (utility_f0 / exp43)")

    def run_arm_outer(arm_name, lock, kind):
        rows, Ls, preds = [], [], []
        for m in MICE:
            other = "mice2" if m == "mice1" else "mice1"
            for sname in train_sessions:
                fr = list(INNER_REPS)
                assert 3 not in fr
                sk = (m, sname, fit_key(fr))
                sc = sig_cache[sk]
                Emp = sc["emp"]
                Q = sc["Q_outer"]
                K_sm, K_om = K_sm_om(m, sname, fr)
                if kind == "A":
                    mu = Emp
                    tau = lock["tau"]
                    Sinv = sc["Sigma_inv"]
                elif kind == "Neg":
                    K = unit_trace_gram(Y[other][sname][:, fr].mean(1)[rng_nc.permutation(2408)])
                    prior = prior_from_kernel(K, Emp, lock["lam"])
                    mu = prior
                    tau = lock["tau"]
                    Sinv = sc["Sigma_inv"]
                else:
                    if kind == "B":
                        K = K_vis
                    elif kind in ("C", "D"):
                        K = combine_kernels({"sm": 0.5, "om": 0.5, "vis": 0.0}, {"sm": K_sm, "om": K_om, "vis": K_vis})
                    else:
                        K = combine_kernels(lock["w"], {"sm": K_sm, "om": K_om, "vis": K_vis})
                    prior = prior_from_kernel(K, Emp, lock["lam"])
                    Sinv = sc["Sigma_inv"]
                    if kind == "C":
                        mu = prior
                    else:
                        mu = eb_shrink(Emp, prior, sc["sigma2"], R=3, kappa=lock["kappa"])
                    tau = lock["tau"]
                L = gaussian_ll(Q, mu, Sinv)
                pack = retrieval_pack(L, util, tau, ids)
                bh = boundary_hit(lock)
                row = dict(
                    mouse=m,
                    session=sname,
                    arm=arm_name,
                    alpha_LW=sc["alpha_LW"],
                    boundary_hit=bh,
                    **{k: pack[k] for k in pack if k not in ("pred_ids", "P", "L")},
                )
                rows.append(row)
                Ls.append(L)
                preds.append(pack["pred_ids"])
                log(
                    f"  {arm_name} {m}/{sname}: preT1={pack['pre_Top1']:.2f} postT1={pack['post_Top1']:.2f} "
                    f"util={pack['utility_OCF']:.3f} uniq={pack['unique_preds']} marg_err={pack['max_marg_err']:.2e}"
                )
        return rows, np.stack(Ls, 0), preds

    stage1_rows = []
    lock_A = dict(lam=1.0, kappa=1.0, tau=best_B["tau"], w={"sm": 0, "om": 0, "vis": 1})
    rA, _, _ = run_arm_outer("A_Ctrl_Emp3_Only", lock_A, "A")
    stage1_rows.extend(rA)
    rB, L_B, pred_B = run_arm_outer("B_Ctrl_Visual_KRR_EB", best_B, "B")
    stage1_rows.extend(rB)
    rC, _, _ = run_arm_outer("C_CrossNeural_Pure_STANDALONE", best_D, "C")
    stage1_rows.extend(rC)
    rD, L_D, pred_D = run_arm_outer("D_EB_Emp3_Plus_CrossNeural", best_D, "D")
    stage1_rows.extend(rD)
    rE, L_E, pred_E = run_arm_outer("E_EB_Emp3_Plus_MultiKernel_All", best_E, "E")
    stage1_rows.extend(rE)
    rN, _, _ = run_arm_outer("NegCtrl_Shuffled_Pure", best_B, "Neg")
    stage1_rows.extend(rN)
    for row in rN:
        assert row["pre_Top1"] < 0.2, row
        assert row["utility_OCF"] <= 15.0, row

    if best_cn_name.startswith("E"):
        L_best, pred_best = L_E, pred_E
    else:
        L_best, pred_best = L_D, pred_D
    np.savez_compressed(CACHE / "outer_logits_B.npz", L=L_B, sessions=train_sessions, mice=MICE)
    np.savez_compressed(CACHE / "outer_logits_best.npz", L=L_best, arm=best_cn_name, sessions=train_sessions, mice=MICE)

    # Ref_exp69_base from saved scores
    z69_1 = np.load(ROOT / "runs/exp69_contrastive_retrieval/f0_mice1.npz")
    z69_2 = np.load(ROOT / "runs/exp69_contrastive_retrieval/f0_mice2.npz")
    ref69 = float(np.mean([z69_1["baseline"].mean(), z69_2["baseline"].mean()]))
    log(f"Ref_exp69_base Exact≈{ref69:.3f} (saved baseline)")

    # ═══════════════ STAGE 2 Exact PNG ═══════════════
    log("Stage 2: REAL Exact PNG (eval_ocf_closed_bank)")
    memo_src = ROOT / "runs/exp70_union_reranker/pairs_f0.npz"
    if not memo_src.exists():
        memo_src = ROOT / "runs/exp69_contrastive_retrieval/pairs_f0.npz"
    assert memo_src.exists(), f"MISSING: {memo_src}"
    memo = ExactPairOCFMemo(OUT / "pairs_f0.npz")
    n_seed = memo.seed_from_neighbors(memo_src, n_glyphs=len(pix))
    for d in ids:
        memo.set(int(d), int(d), 100.0)
    memo.save()
    log(f"memo seeded +{n_seed} from {memo_src.name}")

    def exact_png_for_preds(pred_list):
        scores = {}
        all_sc = []
        idx = 0
        for m in MICE:
            ms = []
            for sname in train_sessions:
                pred = pred_list[idx]
                sc = np.asarray(eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=4), np.float64)
                assert len(sc) == 2408
                scores[(m, sname)] = float(sc.mean())
                ms.append(sc)
                all_sc.append(sc)
                idx += 1
                log(f"  ExactPNG {m}/{sname}={sc.mean():.3f}")
            scores[(m, "mean")] = float(np.mean([x.mean() for x in ms]))
        scores["mean"] = float(np.mean([c.mean() for c in all_sc]))
        scores["_arr"] = np.concatenate(all_sc)
        return scores

    sc_B = exact_png_for_preds(pred_B)
    sc_best = exact_png_for_preds(pred_best)
    memo.save()

    z1 = np.load(ROOT / "runs/exp70_union_reranker/f0_mice1.npz")
    z2 = np.load(ROOT / "runs/exp70_union_reranker/f0_mice2.npz")
    exp70_arr = np.concatenate([np.asarray(z1["score"], np.float64), np.asarray(z2["score"], np.float64)])
    assert len(exp70_arr) == 14448, len(exp70_arr)

    boot_vs_B = paired_sample_bootstrap_z(sc_best["_arr"], sc_B["_arr"], seed=127)

    def glyph_grouped_z(a, b):
        A = a.reshape(6, 2408)
        B = b.reshape(6, 2408)
        d = (A - B).mean(0)
        return paired_sample_bootstrap_z(d, np.zeros_like(d), seed=127)

    gz_vs_B = glyph_grouped_z(sc_best["_arr"], sc_B["_arr"])
    boot_vs_70 = paired_sample_bootstrap_z(sc_best["_arr"], exp70_arr, seed=127)
    gz_vs_70 = glyph_grouped_z(sc_best["_arr"], exp70_arr)

    m1_best = float(np.mean([sc_best[("mice1", s)] for s in train_sessions]))
    m2_best = float(np.mean([sc_best[("mice2", s)] for s in train_sessions]))
    m1_B = float(np.mean([sc_B[("mice1", s)] for s in train_sessions]))
    m2_B = float(np.mean([sc_B[("mice2", s)] for s in train_sessions]))

    def mean_arm(arm):
        xs = [r for r in stage0 if r["arm"] == arm]
        return float(np.mean([r["FEV"] for r in xs]))

    fev_vis = mean_arm("Visual_KRR_Y9_LOGO")
    fev_cn = mean_arm("CrossNeural_BothMice_LOGO")
    fev_gain = fev_cn - fev_vis

    png_best = sc_best["mean"]
    png_B = sc_B["mean"]
    both_mice_delta_pos = (m1_best - EXP70_ANCHOR["mice1"] > 0) and (m2_best - EXP70_ANCHOR["mice2"] > 0)
    both_mice_vs_B = (m1_best - m1_B > 0) and (m2_best - m2_B > 0)

    if png_best >= 24.02 and both_mice_delta_pos:
        verdict = "STRONG_KEEP"
    elif (png_best - png_B) >= 0.80 and gz_vs_B["z"] >= 3.0 and both_mice_vs_B:
        verdict = "MECHANISM_CONFIRMED_ENGINE_GAP"
    elif (png_best - png_B) < 0.30 or (not both_mice_vs_B) or fev_gain <= 0.01:
        verdict = "KILL"
    else:
        verdict = "KILL"

    wall = time.time() - t0
    report = dict(
        experiment="EXP127_T3_CROSS_NEURAL_TRANSLATOR_V2",
        ALLOW_KAGGLE_SUBMIT=False,
        compliance="TRANSDUCTIVE",
        fold0=dict(train_sessions=train_sessions, heldout=heldout, n_ids=2408),
        locks=dict(B=best_B, D=best_D, E=best_E, picked=best_cn_name, loro_scores=dict(B=score_B, D=score_D, E=score_E)),
        Ref_exp69_base=ref69,
        stage0=stage0,
        stage1=stage1_rows,
        stage2=dict(
            B_Ctrl_Visual_KRR_EB={k: v for k, v in sc_B.items() if k != "_arr"},
            best_arm=best_cn_name,
            best={k: v for k, v in sc_best.items() if k != "_arr"},
            exp70_anchor=EXP70_ANCHOR,
            delta_vs_B=png_best - png_B,
            delta_vs_exp70=png_best - EXP70_ANCHOR["mean"],
            boot_vs_B=boot_vs_B,
            glyph_z_vs_B=gz_vs_B,
            boot_vs_exp70=boot_vs_70,
            glyph_z_vs_exp70=gz_vs_70,
            per_mouse=dict(best=dict(mice1=m1_best, mice2=m2_best), B=dict(mice1=m1_B, mice2=m2_B)),
            per_session={f"{m}/{s}": dict(best=sc_best[(m, s)], B=sc_B[(m, s)]) for m in MICE for s in train_sessions},
        ),
        stage0_fev_gain_cn_minus_vis=fev_gain,
        verdict=verdict,
        wall_s=wall,
        unit_tests="PASS",
    )
    (OUT / "REPORT_exp127.json").write_text(json.dumps(clean(report), indent=1))

    print("\n## Pre-Run Gates")
    print(
        f"disjoint=PASS len(ids)=2408 train={train_sessions} heldout={heldout} "
        f"inner_reps={list(INNER_REPS)} unit_tests=PASS NegCtrl_FEV={fev_s:.4f} "
        f"picked_arm={best_cn_name} B_tau={best_B['tau']} boundary_B={boundary_hit(best_B)}"
    )

    print("\n## Stage 0 FEV / MSE / r (mean over 6 blocks)")
    print("| arm | FEV | MSE | r |")
    print("|---|---:|---:|---:|")
    for arm in arms0:
        xs = [r for r in stage0 if r["arm"] == arm]
        print(
            f"| {arm} | {np.mean([r['FEV'] for r in xs]):.4f} | "
            f"{np.mean([r['MSE'] for r in xs]):.4f} | {np.mean([r['r'] for r in xs]):.4f} |"
        )

    print("\n## Stage 1 Standalone Diagnostics (mean over sessions)")
    print("| arm | mouse | preT1 | postT1 | R20 | R100 | uniq/2408 | med_std | tau | util_OCF |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(f"| Ref_exp69_base | mean | — | — | — | — | — | — | — | {ref69:.3f} |")
    for arm in (
        "A_Ctrl_Emp3_Only",
        "B_Ctrl_Visual_KRR_EB",
        "C_CrossNeural_Pure_STANDALONE",
        "D_EB_Emp3_Plus_CrossNeural",
        "E_EB_Emp3_Plus_MultiKernel_All",
        "NegCtrl_Shuffled_Pure",
    ):
        for m in MICE:
            xs = [r for r in stage1_rows if r["arm"] == arm and r["mouse"] == m]
            print(
                f"| {arm} | {m} | {np.mean([r['pre_Top1'] for r in xs]):.2f} | "
                f"{np.mean([r['post_Top1'] for r in xs]):.2f} | "
                f"{np.mean([r['post_R20'] for r in xs]):.2f} | "
                f"{np.mean([r['post_R100'] for r in xs]):.2f} | "
                f"{np.mean([r['unique_preds'] for r in xs]):.0f} | "
                f"{np.mean([r['med_row_std'] for r in xs]):.4f} | "
                f"{xs[0]['locked_tau']:.2f} | {np.mean([r['utility_OCF'] for r in xs]):.3f} |"
            )

    print("\n## Stage 2 Exact PNG")
    print("| arm | m1 | m2 | mean | Δ vs B | Δ vs exp70 | glyph_z vs B | glyph_z vs exp70 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    print(
        f"| B_Ctrl_Visual_KRR_EB | {m1_B:.3f} | {m2_B:.3f} | {png_B:.3f} | 0 | "
        f"{png_B-EXP70_ANCHOR['mean']:+.3f} | — | — |"
    )
    print(
        f"| {best_cn_name} | {m1_best:.3f} | {m2_best:.3f} | {png_best:.3f} | "
        f"{png_best-png_B:+.3f} | {png_best-EXP70_ANCHOR['mean']:+.3f} | "
        f"{gz_vs_B['z']:.2f} | {gz_vs_70['z']:.2f} |"
    )
    print(
        f"| exp70_anchor | {EXP70_ANCHOR['mice1']:.3f} | {EXP70_ANCHOR['mice2']:.3f} | "
        f"{EXP70_ANCHOR['mean']:.3f} | — | 0 | — | — |"
    )
    print("\nPer-session Exact PNG (best / B):")
    for m in MICE:
        for s in train_sessions:
            print(
                f"  {m}/{s}: {sc_best[(m,s)]:.3f} / {sc_B[(m,s)]:.3f} "
                f"(Δ {sc_best[(m,s)]-sc_B[(m,s)]:+.3f})"
            )

    print(
        f"\n## Verdict\nverdict={verdict}\nfev_gain_CN_vs_Vis={fev_gain:+.4f}\n"
        f"wall_s={wall:.2f}\nALLOW_KAGGLE_SUBMIT=False"
    )
    print(f"Wrote {OUT / 'REPORT_exp127.json'}\nSTOP")


if __name__ == "__main__":
    main()
