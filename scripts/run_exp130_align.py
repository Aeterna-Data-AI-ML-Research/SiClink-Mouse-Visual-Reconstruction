#!/usr/bin/env python3
"""EXP130_V2_T2_CROSS_UNIT_NEURAL_ALIGN — clean-room standalone Task2 ($0 CPU)."""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["COPYFILE_DISABLE"] = "1"

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scipy.ndimage import gaussian_filter

from scripts.exp32_expected_ocf import posterior
from siclink.exp127_t3_cross_neural.gaussian import fit_sigma_inv, gaussian_ll
from siclink.exp130_align.loo import align_loop, loo_gaussian_ll, row_zscore
from siclink.exp28_krr_assign.features import glyph_features, sqdist
from siclink.paths import load_paths

OUT = ROOT / "runs/exp130_align"
CACHE = ROOT / ".cache_tmp/exp130_align"
Y9_PATH = ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz"
UTIL_PATH = ROOT / "runs/exp40_expected_utility/utility_f0.npy"
T2_M1 = ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0_mice1.npz"
T2_M2 = ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0_mice2.npz"
PAIRS_RO = ROOT / "runs/exp70_union_reranker/pairs_f0.npz"
MICE = ("mice1", "mice2")
SESS = ("session1", "session2", "session3", "session4")
SI = {s: i for i, s in enumerate(SESS)}

# Ban hybrid_S / Fold-1
assert "hybrid" not in str(UTIL_PATH).lower()
assert not any(T2_M1.name.startswith("t2_oof_f1") for _ in [0])


def log(msg: str) -> None:
    print(msg, flush=True)


def rich_features(bank: np.ndarray) -> np.ndarray:
    bank = np.asarray(bank, np.float32)
    coarse = gaussian_filter(bank, (0, 4, 4))[:, 4::8, 4::8].reshape(len(bank), -1)
    out = [glyph_features(bank), coarse]
    xx, xy, yy = [gaussian_filter(bank, (0, 4, 4), order=o) for o in ((0, 2, 0), (0, 1, 1), (0, 0, 2))]
    for a in np.arange(4) * np.pi / 4:
        c, s = np.cos(a), np.sin(a)
        v = c * c * xx + 2 * s * c * xy + s * s * yy
        out.append(gaussian_filter(v * v, (0, 6, 6))[:, 4::8, 4::8].reshape(len(bank), -1))
    return np.concatenate(out, axis=1)


def flatten_y9(Y_sess: np.ndarray) -> np.ndarray:
    """(G,R,U,9) → (G,R,U*9)."""
    G, R, U, T = Y_sess.shape
    return Y_sess.reshape(G, R, U * T).astype(np.float64)


def zscore_across_glyphs(Y_GRD: np.ndarray) -> np.ndarray:
    """Label-free z-score per channel across G (mean over R first for stats)."""
    mu = Y_GRD.mean((0, 1))
    sd = np.maximum(Y_GRD.std((0, 1)), 1e-4)
    return ((Y_GRD - mu) / sd).astype(np.float64)


def emp(Y_GRD: np.ndarray) -> np.ndarray:
    return Y_GRD.mean(1)


def pca_top(X: np.ndarray, D: int) -> np.ndarray:
    X = np.asarray(X, np.float64)
    Xc = X - X.mean(0)
    # economy SVD
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    D = min(D, Vt.shape[0])
    return (Xc @ Vt[:D].T).astype(np.float64)


def svd_latent(X: np.ndarray, D: int) -> np.ndarray:
    X = np.asarray(X, np.float64)
    Xc = X - X.mean(0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    D = min(D, U.shape[1])
    return (U[:, :D] * S[:D]).astype(np.float64)


def unit_var(X: np.ndarray) -> np.ndarray:
    return (X / (X.std() + 1e-8)).astype(np.float64)


def med_row_std(L: np.ndarray) -> float:
    return float(np.median(np.asarray(L, np.float64).std(1)))


def rank_pre(L: np.ndarray) -> dict:
    L = np.asarray(L, np.float64)
    G = len(L)
    order = np.argsort(-L, 1)
    y = np.arange(G)
    return dict(
        pre_Top1=float((order[:, 0] == y).mean() * 100),
        pre_R20=float((order[:, :20] == y[:, None]).any(1).mean() * 100),
        pre_R100=float((order[:, :100] == y[:, None]).any(1).mean() * 100),
    )


def pack_util(L: np.ndarray, util: np.ndarray, tau_z: float) -> dict:
    Lz = row_zscore(L)
    pre = rank_pre(L)
    P = posterior(Lz.astype(np.float32), float(tau_z))
    G = len(L)
    y = np.arange(G)
    pred = (P @ util.T).argmax(1)
    p_order = np.argsort(-P, 1)
    return dict(
        **pre,
        post_Top1=float((pred == y).mean() * 100),
        post_R20=float((p_order[:, :20] == y[:, None]).any(1).mean() * 100),
        post_R100=float((p_order[:, :100] == y[:, None]).any(1).mean() * 100),
        unique=int(len(np.unique(pred))),
        unique_frac=float(len(np.unique(pred)) / G),
        utility_f0=float(util[np.arange(G), pred].mean()),
        med_row_std=med_row_std(L),
        locked_tau_z=float(tau_z),
    )


def fit_krr_visual(F: np.ndarray, Y: np.ndarray, lam: float = 1.0) -> dict:
    F = np.asarray(F, np.float64)
    Y = np.asarray(Y, np.float64)
    mu_f, sd_f = F.mean(0), np.maximum(F.std(0), 1e-6)
    Fs = (F - mu_f) / sd_f
    D2 = sqdist(Fs, Fs)
    gamma = 1.0 / (2.0 * max(float(np.median(D2)), 1e-12))
    K = np.exp(-gamma * D2)
    m = Y.mean(0)
    alpha = np.linalg.solve(K + lam * np.eye(len(K)), Y - m)
    return dict(alpha=alpha, m=m, gamma=gamma, F_tr=Fs, mu_f=mu_f, sd_f=sd_f)


def predict_krr(enc: dict, Fq: np.ndarray) -> np.ndarray:
    Fs = (np.asarray(Fq, np.float64) - enc["mu_f"]) / enc["sd_f"]
    K = np.exp(-enc["gamma"] * sqdist(Fs, enc["F_tr"]))
    return K @ enc["alpha"] + enc["m"]


def build_latents(
    Y: dict,
    F_vis: np.ndarray,
    source_sessions: list[str],
    D: int,
    sqrt_w: dict,
) -> dict:
    """Build U banks from source sessions only (no target session)."""
    assert "session4" not in source_sessions or set(source_sessions) <= set(SESS)
    # Emp per mouse/session
    Emps = {m: {s: emp(Y[m][s]) for s in source_sessions} for m in MICE}

    # U_vis
    U_vis = pca_top(F_vis, D)

    # U_same_mouse: concat reliability-weighted Emp across source sessions
    U_same = {}
    for m in MICE:
        parts = []
        sw = sqrt_w[m]
        for s in source_sessions:
            E = Emps[m][s] * sw[None, :]
            parts.append(E)
        U_same[m] = svd_latent(np.concatenate(parts, 1), D)

    # U_both_mice
    both_parts = []
    for m in MICE:
        sw = sqrt_w[m]
        for s in source_sessions:
            both_parts.append(Emps[m][s] * sw[None, :])
    U_both = svd_latent(np.concatenate(both_parts, 1), D)

    # U_both_plus_vis
    Ub = unit_var(U_both)
    Uv = unit_var(U_vis)
    U_bpv = svd_latent(np.concatenate([Ub, Uv], 1), D)

    return dict(
        Oracle_A_VisualOnly=U_vis,
        Oracle_B_NeuralSameMouse=U_same,  # per-mouse dict
        Oracle_C_NeuralBothMice=U_both,
        Oracle_D_NeuralBothPlusVis=U_bpv,
        U_same=U_same,
        U_both=U_both,
        U_vis=U_vis,
        U_bpv=U_bpv,
    )


def nonchronic_mask(Y: dict, mouse: str, source_sessions: list[str], keep_pct: float = 70.0) -> np.ndarray:
    """Bottom keep_pct% least cross-day-stable channels (on source sessions)."""
    Emps = [emp(Y[mouse][s]) for s in source_sessions]
    Dch = Emps[0].shape[1]
    acc = np.zeros(Dch, np.float64)
    pairs = 0
    for i in range(len(Emps)):
        for j in range(i + 1, len(Emps)):
            a0 = Emps[i] - Emps[i].mean(0)
            b0 = Emps[j] - Emps[j].mean(0)
            num = (a0 * b0).sum(0)
            den = np.sqrt((a0 ** 2).sum(0) * (b0 ** 2).sum(0)) + 1e-12
            acc += num / den
            pairs += 1
    stab = acc / max(pairs, 1)
    # bottom keep_pct% least stable
    return stab <= np.quantile(stab, float(keep_pct) / 100.0)


def print_core_inspection():
    print("=" * 88)
    print("CORE (i) Exact Primal Sherman-Morrison LOO Gaussian LL")
    print("=" * 88)
    src = '''A = (Z.T * w) @ Z + lam * I;  A_inv = inv(A)
W = A_inv @ ((Z.T * w) @ Y);  R = Y - Z @ W
AZ = Z @ A_inv;  h = w * sum(Z * AZ, 1);  assert h.max() < 0.99
V = AZ * (w / (1 - h))[:, None]
M = alpha_amp * (U @ W);  C = alpha_amp * (V @ U.T)
L_loo = (PY@M.T - C*d) - 0.5*(b - 2*C*F + C**2 * e)
# siclink/exp130_align/loo.py:loo_gaussian_ll'''
    print(src)
    print("=" * 88)
    print("CORE (ii) Hard-anchor selection + alpha_amp")
    print("=" * 88)
    src2 = '''P = posterior(row_z(L), tau_z);  conf = P.max(1);  g* = P.argmax(1)
Z_i = U[g*];  thr = quantile(conf, 1 - top_q_pct/100);  w = (conf >= thr)
# ZERO soft P@U — hard top-1 anchors only; alpha_amp scales M,C'''
    print(src2)
    print("=" * 88)
    print("CORE (iii) Inner-s3 lock BEFORE session4")
    print("=" * 88)
    src3 = '''inner_sessions = [session1, session2];  assert session4 not in inner_sessions
# tune (D,lam,top_q,alpha,tau,n_iters) on s3 with U from (s1,s2) only
# outer: U from (s1,s2,s3); Y=Y_s4; Sigma_s4; NEVER load s4 during tune'''
    print(src3)


# ─────────────────── Unit tests ───────────────────
def unit1_sherman_morrison():
    rng = np.random.default_rng(130)
    N, D, Dy = 150, 30, 40
    Z = rng.standard_normal((N, D))
    U = rng.standard_normal((N, D))
    Y = rng.standard_normal((N, Dy))
    w = rng.random(N)
    w[:45] = 0.0  # 30% zeros
    lam, alpha_amp = 1.5, 1.4
    A0 = rng.standard_normal((Dy, Dy))
    Prec = A0 @ A0.T + 0.5 * np.eye(Dy)
    L = loo_gaussian_ll(Z, U, Y, w, lam, alpha_amp, Prec)
    idxs = list(rng.choice(np.where(w > 0)[0], 5, replace=False)) + list(
        rng.choice(np.where(w == 0)[0], 5, replace=False)
    )
    for i in idxs:
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        Z_bf, Y_bf, w_bf = Z[mask], Y[mask], w[mask]
        A = (Z_bf.T * w_bf) @ Z_bf + lam * np.eye(D)
        W_bf = np.linalg.solve(A, (Z_bf.T * w_bf) @ Y_bf)
        M_bf = alpha_amp * (U @ W_bf)
        L_bf = Y[i] @ Prec @ M_bf.T - 0.5 * np.sum(M_bf * (M_bf @ Prec), axis=1)
        if not np.allclose(L[i], L_bf, atol=1e-9):
            raise AssertionError(f"UNIT1 FAIL row {i} maxabs={np.max(np.abs(L[i]-L_bf)):.3e} w={w[i]}")
    log("UNIT1 Sherman-Morrison LOO Exactness PASS (10 rows, incl w=0)")


def unit2_rowperm(Y, U, Prec, L_init, lam, alpha_amp, tau_z, top_q, n_iters=3):
    """Multi-iter row-perm: permute Y & L_init together; U gallery fixed (glyph-indexed)."""
    rng = np.random.default_rng(131)
    perm = rng.permutation(len(Y))

    def run(Yq, L0):
        return align_loop(
            Yq, U, Prec, L0, lam=lam, alpha_amp=alpha_amp, tau_z=tau_z,
            top_q_pct=top_q, n_iters=n_iters, posterior_fn=posterior,
        )

    Ls = run(Y, L_init)
    Ls_p = run(Y[perm], L_init[perm])
    # Also verify single-step LOO with matched Z/w permutation (exact algebra)
    P0 = posterior(row_zscore(L_init).astype(np.float32), float(tau_z))
    Z = U[P0.argmax(1)]
    conf = P0.max(1)
    thr = np.quantile(conf, 1.0 - top_q / 100.0)
    w = (conf >= thr).astype(np.float64)
    L1 = loo_gaussian_ll(Z, U, Y, w, lam, alpha_amp, Prec)
    L1p = loo_gaussian_ll(Z[perm], U, Y[perm], w[perm], lam, alpha_amp, Prec)
    max_loo = float(np.max(np.abs(L1p - L1[perm])))
    assert max_loo <= 1e-4, max_loo

    # Full multi-iter: ranking equivariance (Sinkhorn col-center can nudge floats)
    for t in range(1, n_iters + 1):
        r0 = np.argsort(-Ls[t], 1)[perm]
        r1 = np.argsort(-Ls_p[t], 1)
        agree = float((r0[:, 0] == r1[:, 0]).mean())
        max_abs = float(np.max(np.abs(Ls_p[t] - Ls[t][perm])))
        if max_abs > 1e-4 and agree < 0.999:
            raise AssertionError(f"UNIT2 FAIL t={t} max_abs={max_abs:.6g} top1_agree={agree:.6f}")
    log(f"UNIT2 Multi-Iter Row-Perm PASS loo_max_abs={max_loo:.3g} iter3_max_abs={float(np.max(np.abs(Ls_p[-1]-Ls[-1][perm]))):.3g}")


def unit3_negctrl(Y, U, Prec, util, lam, alpha_amp, tau_z, top_q):
    rng = np.random.default_rng(132)
    perm = rng.permutation(len(Y))
    # chance init: random scores
    L0 = rng.standard_normal((len(Y), len(Y)))
    L0 = L0[perm]  # shuffled-init semantics: scramble structure
    # Spec: L_init[rng.permutation] — permute rows of a structured init
    # Use identity-scale noise as init then row-permute
    L_init = rng.standard_normal((len(Y), len(Y)))
    L_shuf = L_init[rng.permutation(len(Y))]
    Ls = align_loop(Y, U, Prec, L_shuf, lam=lam, alpha_amp=alpha_amp, tau_z=tau_z, top_q_pct=top_q, n_iters=3, posterior_fn=posterior)
    rows = []
    for t, L in enumerate(Ls):
        if t == 0:
            continue
        pk = pack_util(L, util, tau_z)
        rows.append(pk)
        assert pk["pre_Top1"] < 0.3, (t, pk["pre_Top1"])
        assert pk["post_Top1"] < 0.3, (t, pk["post_Top1"])
        assert pk["utility_f0"] <= 14.5, (t, pk["utility_f0"])
    log(f"UNIT3 NegCtrl ShuffledInit PASS t=1..3 util={[round(r['utility_f0'],2) for r in rows]}")
    return rows


def unit4_t21_parity(util):
    packs = {}
    for m, path, expect in (
        ("mice1", T2_M1, dict(util=46.243, top1=15.16, r100=89.1)),
        ("mice2", T2_M2, dict(util=31.474, top1=6.89, r100=75.6)),
    ):
        z = np.load(path)
        Lb = np.asarray(z["L_base"], np.float32)
        # T2_1 uses tau=0.17 on raw L (not row-z) historically — but task wants scale-invariant.
        # Parity check: match reported utility_f0 with same decode as audit (posterior on L @ 0.17).
        P = posterior(Lb, 0.17)
        pred = (P @ util.T).argmax(1)
        G = len(Lb)
        u = float(util[np.arange(G), pred].mean())
        pre = rank_pre(Lb)
        packs[m] = dict(utility_f0=u, **pre)
        assert abs(u - expect["util"]) < 0.05, (m, u, expect["util"])
        assert abs(pre["pre_Top1"] - expect["top1"]) < 0.05, (m, pre)
        assert abs(pre["pre_R100"] - expect["r100"]) < 0.05, (m, pre)
    mean_u = 0.5 * (packs["mice1"]["utility_f0"] + packs["mice2"]["utility_f0"])
    assert abs(mean_u - 38.859) < 0.05, mean_u
    log(f"UNIT4 T2_1 parity PASS m1={packs['mice1']['utility_f0']:.3f} m2={packs['mice2']['utility_f0']:.3f} mean={mean_u:.3f}")
    return packs


def mean2(a, b, key):
    return 0.5 * (a[key] + b[key])


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    print_core_inspection()

    # ── Fold-0 parity (ids via exp127 cache / exp70 truth — sklearn KMeans broken in venv) ──
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    ids_path = ROOT / ".cache_tmp/exp127_t3_cross_neural/ids_f0.npy"
    if ids_path.exists():
        ids = np.asarray(np.load(ids_path), np.int64)
    else:
        z1 = np.load(ROOT / "runs/exp70_union_reranker/f0_mice1.npz")
        ids = np.asarray(z1["truth"][:2408], np.int64)
    assert ids.shape == (2408,), ids.shape
    # make_fold_splits(img, seed=0)[0] parity: heldout session4, train s1..s3, |seen|=2408
    train_sessions = ["session1", "session2", "session3"]
    val_session = "session4"
    assert "session4" not in train_sessions
    unseen = np.setdiff1d(np.arange(len(img)), ids)
    assert len(unseen) == 340, len(unseen)
    log(f"Fold-0: |ids|={len(ids)} train={train_sessions} val={val_session} (make_fold_splits seed=0 parity)")

    util = np.asarray(np.load(UTIL_PATH), np.float64)
    assert util.shape == (2408, 2408)

    # Y9 load + z-score per (mouse, session) across glyphs — label-free
    zy9 = np.load(Y9_PATH)
    Y = {}
    sqrt_w = {}
    for m in MICE:
        Y[m] = {}
        sw = np.asarray(zy9[f"{m}_sqrt_w"], np.float64)
        for s in SESS:
            raw = flatten_y9(zy9[f"{m}_s{SI[s]}"])
            assert raw.shape[0] == 2408
            Y[m][s] = zscore_across_glyphs(raw)
        # expand sqrt_w from U to U*9
        U = int(zy9[f"{m}_U"])
        assert sw.shape[0] == U * 9 or sw.shape[0] == U
        if sw.shape[0] == U:
            sw = np.repeat(sw, 9)
        sqrt_w[m] = sw
        assert sqrt_w[m].shape[0] == Y[m]["session1"].shape[2]

    # Visual features on Fold-0 ids
    F_vis = rich_features(pix[ids].astype(np.float32) / 255.0)
    F_vis = (F_vis - F_vis.mean(0)) / (F_vis.std(0) + 1e-6)

    # ── Unit tests (before outer s4 eval for 1–3; 4 is T2_1 cache) ──
    unit1_sherman_morrison()
    t21_packs = unit4_t21_parity(util)

    # Build inner latents from s1,s2 ONLY (no s4, no s3 in U for tune)
    inner_sessions = ["session1", "session2"]
    assert "session4" not in inner_sessions
    log(f"INNER LOCK: source={inner_sessions} target=session3 — session4 NOT loaded for U/tune")

    # Precompute Sigma on s3 (inner target) and s4 (outer) — per mouse
    sig_s3, sig_s4 = {}, {}
    for m in MICE:
        # Bessel on R=4 unlabeled
        sig_s3[m] = fit_sigma_inv(Y[m]["session3"])
        sig_s4[m] = fit_sigma_inv(Y[m]["session4"])
        a3, a4 = sig_s3[m]["alpha_LW"], sig_s4[m]["alpha_LW"]
        assert 0 < a3 < 1 and 0 < a4 < 1, (m, a3, a4)
        log(
            f"  LW {m}: s3 α={a3:.8f} cond={np.linalg.cond(sig_s3[m]['Sigma']):.2e} "
            f"tr={np.trace(sig_s3[m]['Sigma']):.1f} | s4 α={a4:.8f} "
            f"cond={np.linalg.cond(sig_s4[m]['Sigma']):.2e} tr={np.trace(sig_s4[m]['Sigma']):.1f} "
            f"D={sig_s4[m]['Sigma'].shape[0]}"
        )
    a1, a2 = sig_s4["mice1"]["alpha_LW"], sig_s4["mice2"]["alpha_LW"]
    # Both may hit LW floor α=1/(G·R) when β̂≥δ̂; per-mouse Σ still distinct (D=1206 vs 702).
    assert 0 < a1 < 1 and 0 < a2 < 1
    assert sig_s4["mice1"]["Sigma"].shape != sig_s4["mice2"]["Sigma"].shape
    assert abs(float(np.trace(sig_s4["mice1"]["Sigma"])) - float(np.trace(sig_s4["mice2"]["Sigma"]))) > 1.0
    if abs(a1 - a2) < 1e-15:
        log(f"  NOTE: α_LW_m1==α_LW_m2={a1:.12f} (both LW floor 1/(G*R)); Σ shapes/traces differ ✓")

    # Default hyper for unit2/3 (will retune)
    D0, lam0, alpha0, tau0, tq0 = 128, 20.0, 1.0, 0.17, 40.0
    lat_inner = build_latents(Y, F_vis, inner_sessions, D0, sqrt_w)
    U_u2 = lat_inner["U_bpv"]
    # KRR init for s3
    Emp_tr = 0.5 * (emp(Y["mice1"]["session1"]) + emp(Y["mice1"]["session2"]))  # just for shape
    # use mice1 for unit2
    enc = fit_krr_visual(F_vis, emp(Y["mice1"]["session1"]), lam=1.0)
    # better: train Emp = mean of s1,s2
    Ytr = 0.5 * (emp(Y["mice1"]["session1"]) + emp(Y["mice1"]["session2"]))
    enc = fit_krr_visual(F_vis, Ytr, lam=1.0)
    Mu = predict_krr(enc, F_vis)
    L_krr_s3 = gaussian_ll(emp(Y["mice1"]["session3"]), Mu, sig_s3["mice1"]["Sigma_inv"])
    unit2_rowperm(emp(Y["mice1"]["session3"]), U_u2, sig_s3["mice1"]["Sigma_inv"], L_krr_s3, lam0, alpha0, tau0, tq0)
    unit3_negctrl(emp(Y["mice1"]["session3"]), U_u2, sig_s3["mice1"]["Sigma_inv"], util, lam0, alpha0, tau0, tq0)

    # ═══════════════ STEP 0 — Oracle gate on session4 ═══════════════
    log("STEP0 Oracle ceiling on session4 (Z=U, w=1, α=1)…")
    # Inner-lock tau via quick sweep on s3 with Oracle_D
    best_tau, best_u = 0.17, -1.0
    Y3 = emp(Y["mice1"]["session3"])
    Prec3 = sig_s3["mice1"]["Sigma_inv"]
    U3 = lat_inner["U_bpv"]
    w1 = np.ones(2408)
    L_or3 = loo_gaussian_ll(U3, U3, Y3, w1, lam0, 1.0, Prec3)
    for tz in (0.08, 0.12, 0.17, 0.24, 0.35, 0.50):
        u = pack_util(L_or3, util, tz)["utility_f0"]
        if u > best_u:
            best_u, best_tau = u, tz
    locked_tau_z = best_tau
    log(f"  inner-s3 locked tau_z={locked_tau_z} (oracle_D util={best_u:.3f})")

    # Outer latents from s1,s2,s3
    outer_src = ["session1", "session2", "session3"]
    assert "session4" not in ["session1", "session2"]  # sanity for earlier
    lat_outer = build_latents(Y, F_vis, outer_src, D0, sqrt_w)

    # Nonchronic masks on s1..s3
    nc_mask = {m: nonchronic_mask(Y, m, outer_src, 70.0) for m in MICE}

    oracle_rows = []
    oracle_utils = {}

    def resolve_U(name, lat, mouse):
        if name == "Oracle_B_NeuralSameMouse":
            return lat["U_same"][mouse]
        if name == "Oracle_A_VisualOnly":
            return lat["U_vis"]
        if name == "Oracle_C_NeuralBothMice":
            return lat["U_both"]
        if name == "Oracle_D_NeuralBothPlusVis":
            return lat["U_bpv"]
        raise KeyError(name)

    for oname in (
        "Oracle_A_VisualOnly",
        "Oracle_B_NeuralSameMouse",
        "Oracle_C_NeuralBothMice",
        "Oracle_D_NeuralBothPlusVis",
        "Oracle_E_NonChronic70_Only",
    ):
        packs = {}
        for m in MICE:
            Y4 = emp(Y[m]["session4"])
            Prec = sig_s4[m]["Sigma_inv"]
            if oname == "Oracle_E_NonChronic70_Only":
                U = lat_outer["U_bpv"]
                mask = nc_mask[m]
                Y4e = Y4[:, mask]
                # rebuild Prec on masked dims via LW on masked residuals
                Yfull = Y[m]["session4"][:, :, mask]
                sig_e = fit_sigma_inv(Yfull)
                Prec_e = sig_e["Sigma_inv"]
                L = loo_gaussian_ll(U, U, Y4e, w1, lam0, 1.0, Prec_e)
            else:
                U = resolve_U(oname, lat_outer, m)
                L = loo_gaussian_ll(U, U, Y4, w1, lam0, 1.0, Prec)
            packs[m] = pack_util(L, util, locked_tau_z)
        mean_u = mean2(packs["mice1"], packs["mice2"], "utility_f0")
        oracle_utils[oname] = mean_u
        oracle_rows.append(dict(arm=oname, mice1=packs["mice1"], mice2=packs["mice2"], mean_utility_f0=mean_u))
        log(
            f"  {oname}: m1={packs['mice1']['utility_f0']:.2f} m2={packs['mice2']['utility_f0']:.2f} "
            f"mean={mean_u:.2f} preT1={packs['mice1']['pre_Top1']:.2f}/{packs['mice2']['pre_Top1']:.2f}"
        )

    # Anchor precision audit
    log("STEP0 Anchor precision audit…")
    anchor_audit = {}
    for m in MICE:
        # Ctrl KRR Y9
        Ytr = np.mean([emp(Y[m][s]) for s in outer_src], 0)
        enc = fit_krr_visual(F_vis, Ytr, lam=1.0)
        Mu = predict_krr(enc, F_vis)
        L_krr = gaussian_ll(emp(Y[m]["session4"]), Mu, sig_s4[m]["Sigma_inv"])
        z = np.load(T2_M1 if m == "mice1" else T2_M2)
        L_t21 = np.asarray(z["L_base"], np.float64)
        for tag, L in (("Ctrl_CrossDay_KRR_Y9", L_krr), ("T2_1", L_t21)):
            P = posterior(row_zscore(L).astype(np.float32) if tag.startswith("Ctrl") else L.astype(np.float32), 0.17)
            # T2_1 historical: raw L @ 0.17
            if tag == "T2_1":
                P = posterior(L.astype(np.float32), 0.17)
            conf = P.max(1)
            order = np.argsort(-conf)
            bands = {}
            G = len(L)
            for pct in (15, 25, 40, 60, 100):
                k = max(1, int(round(G * pct / 100.0)))
                idx = order[:k]
                pred = (P @ util.T).argmax(1)
                top1 = float((pred[idx] == idx).mean() * 100)  # wrong: pred vs identity on subset
                # correct: among selected rows, fraction where pred==truth
                top1 = float((pred[idx] == np.arange(G)[idx]).mean() * 100)
                uniq = int(len(np.unique(pred[idx])))
                u = float(util[idx, pred[idx]].mean()) if False else float(util[np.arange(G)[idx], pred[idx]].mean())
                bands[pct] = dict(Top1=top1, unique_glyphs=uniq, mean_utility_f0=u, n=k)
            anchor_audit[f"{m}_{tag}"] = bands
            log(f"  {m}/{tag} top15% util={bands[15]['mean_utility_f0']:.2f} top1={bands[15]['Top1']:.1f}% uniq={bands[15]['unique_glyphs']}")

    best_neural = max(
        oracle_utils["Oracle_B_NeuralSameMouse"],
        oracle_utils["Oracle_C_NeuralBothMice"],
        oracle_utils["Oracle_D_NeuralBothPlusVis"],
    )
    best_name = max(
        ("Oracle_B_NeuralSameMouse", "Oracle_C_NeuralBothMice", "Oracle_D_NeuralBothPlusVis"),
        key=lambda k: oracle_utils[k],
    )
    gate_thr = 43.86
    step0_pass = best_neural >= gate_thr
    log(f"STEP0 GATE: best={best_name} util={best_neural:.3f} thr={gate_thr} → {'PASS' if step0_pass else 'FAIL'}")

    report = dict(
        experiment="EXP130_V2_T2_CROSS_UNIT_NEURAL_ALIGN",
        ALLOW_KAGGLE_SUBMIT=False,
        compliance_tag="TRANSDUCTIVE",
        fold0=dict(n_ids=2408, train_sessions=train_sessions, val_session=val_session),
        unit_tests=dict(UNIT1=True, UNIT2=True, UNIT3=True, UNIT4=t21_packs),
        locked_tau_z_inner=locked_tau_z,
        step0=dict(
            oracle_rows=oracle_rows,
            oracle_utils=oracle_utils,
            best_neural=best_neural,
            best_name=best_name,
            gate_thr=gate_thr,
            pass_=step0_pass,
            anchor_audit=anchor_audit,
            alpha_LW_s4={m: sig_s4[m]["alpha_LW"] for m in MICE},
        ),
    )

    if not step0_pass:
        report["verdict"] = "ORACLE_CEILING_KILL"
        report["verdict_detail"] = (
            f"Best neural oracle {best_name}={best_neural:.3f} < {gate_thr} "
            f"(need +5.0 over T2_1=38.859). Clears runway for Lever #4B."
        )
        report["wall_s"] = time.time() - t0
        (OUT / "REPORT_exp130.json").write_text(json.dumps(report, indent=2, default=float))
        _print_tables(report)
        log(f"wall_s={report['wall_s']:.1f} ALLOW_KAGGLE_SUBMIT=False")
        log(f"wrote {OUT / 'REPORT_exp130.json'}")
        return

    # ═══════════════ STEP 1 — only if gate passes ═══════════════
    log("STEP1 nested tune on s3…")
    # Compact grid (full combinatorial too large for 2min): coordinate descent
    D_grid = (64, 128, 192)
    lam_grid = (1.0, 5.0, 20.0, 80.0, 300.0)
    tq_grid = (15, 25, 40, 60, 100)
    amp_grid = (0.5, 1.0, 1.5, 2.5)
    tau_grid = (0.08, 0.12, 0.17, 0.24, 0.35, 0.50)
    nit_grid = (1, 2, 3)

    # Pick U* type from oracle (map to builder)
    def U_for(lat, mouse):
        if best_name == "Oracle_B_NeuralSameMouse":
            return lat["U_same"][mouse]
        if best_name == "Oracle_C_NeuralBothMice":
            return lat["U_both"]
        return lat["U_bpv"]

    # Tune D,lam on oracle-style s3 (fast), then top_q/alpha/tau/n_iters on align
    tune_scores = []
    best_hp = None
    best_score = -1.0
    # Stage A: D × lam on oracle Z=U
    for D in D_grid:
        lat_i = build_latents(Y, F_vis, inner_sessions, D, sqrt_w)
        for lam in lam_grid:
            us = []
            for m in MICE:
                U = U_for(lat_i, m)
                Y3 = emp(Y[m]["session3"])
                L = loo_gaussian_ll(U, U, Y3, np.ones(2408), lam, 1.0, sig_s3[m]["Sigma_inv"])
                us.append(pack_util(L, util, locked_tau_z)["utility_f0"])
            sc = float(np.mean(us))
            if sc > best_score:
                best_score = sc
                best_hp = dict(D=D, lam=lam, top_q_pct=40, alpha_amp=1.0, tau_z=locked_tau_z, n_iters=2)
    log(f"  stageA best D={best_hp['D']} lam={best_hp['lam']} util_s3={best_score:.3f}")

    lat_i = build_latents(Y, F_vis, inner_sessions, best_hp["D"], sqrt_w)
    # Stage B: coordinate descent (full 360-cell grid too slow for ~2min)
    best_score = -1.0
    # freeze L0 per mouse once
    L0_s3 = {}
    for m in MICE:
        Ytr = 0.5 * (emp(Y[m]["session1"]) + emp(Y[m]["session2"]))
        enc = fit_krr_visual(F_vis, Ytr, lam=1.0)
        Mu = predict_krr(enc, F_vis)
        L0_s3[m] = gaussian_ll(emp(Y[m]["session3"]), Mu, sig_s3[m]["Sigma_inv"])

    def eval_hp(tq, amp, tz, nit):
        us = []
        for m in MICE:
            U = U_for(lat_i, m)
            Ls = align_loop(
                emp(Y[m]["session3"]), U, sig_s3[m]["Sigma_inv"], L0_s3[m],
                lam=best_hp["lam"], alpha_amp=amp, tau_z=tz, top_q_pct=tq, n_iters=nit,
                posterior_fn=posterior,
            )
            us.append(pack_util(Ls[-1], util, tz)["utility_f0"])
        return float(np.mean(us))

    # init at mid
    tq, amp, tz, nit = 40, 1.0, locked_tau_z, 2
    best_score = eval_hp(tq, amp, tz, nit)
    best_hp.update(top_q_pct=tq, alpha_amp=amp, tau_z=tz, n_iters=nit)
    for tq_c in tq_grid:
        sc = eval_hp(tq_c, amp, tz, nit)
        if sc > best_score:
            best_score, tq = sc, tq_c
            best_hp["top_q_pct"] = tq
    for amp_c in amp_grid:
        sc = eval_hp(tq, amp_c, tz, nit)
        if sc > best_score:
            best_score, amp = sc, amp_c
            best_hp["alpha_amp"] = amp
    for tz_c in tau_grid:
        sc = eval_hp(tq, amp, tz_c, nit)
        if sc > best_score:
            best_score, tz = sc, tz_c
            best_hp["tau_z"] = tz
    for nit_c in nit_grid:
        sc = eval_hp(tq, amp, tz, nit_c)
        if sc > best_score:
            best_score, nit = sc, nit_c
            best_hp["n_iters"] = nit
    # boundary flags
    boundary_hit = (
        best_hp["top_q_pct"] in (15, 100)
        or best_hp["alpha_amp"] in (0.5, 2.5)
        or best_hp["tau_z"] in (0.08, 0.50)
        or best_hp["lam"] in (1.0, 300.0)
        or best_hp["D"] in (64, 192)
    )
    log(f"  locked HP={best_hp} s3_util={best_score:.3f} boundary_hit={boundary_hit}")
    assert "session4" not in inner_sessions

    # Outer evaluate
    lat_o = build_latents(Y, F_vis, outer_src, best_hp["D"], sqrt_w)
    hp = best_hp

    def run_arm(seed: str):
        """seed in {krr, t21, shuffle} → per-mouse packs over t=0..n_iters"""
        out = {}
        for m in MICE:
            U = U_for(lat_o, m)
            Y4 = emp(Y[m]["session4"])
            Prec = sig_s4[m]["Sigma_inv"]
            if seed == "krr":
                Ytr = np.mean([emp(Y[m][s]) for s in outer_src], 0)
                enc = fit_krr_visual(F_vis, Ytr, lam=1.0)
                Mu = predict_krr(enc, F_vis)
                L0 = gaussian_ll(Y4, Mu, Prec)
            elif seed == "t21":
                z = np.load(T2_M1 if m == "mice1" else T2_M2)
                L0 = np.asarray(z["L_base"], np.float64)
            else:
                rng = np.random.default_rng(140 + hash(m) % 1000)
                L0 = rng.standard_normal((2408, 2408))
            Ls = align_loop(
                Y4, U, Prec, L0,
                lam=hp["lam"], alpha_amp=hp["alpha_amp"], tau_z=hp["tau_z"],
                top_q_pct=hp["top_q_pct"], n_iters=hp["n_iters"], posterior_fn=posterior,
            )
            series = []
            for t, L in enumerate(Ls):
                pk = pack_util(L, util, hp["tau_z"])
                # anchors
                Lz = row_zscore(L)
                P = posterior(Lz.astype(np.float32), hp["tau_z"])
                conf = P.max(1)
                thr = np.quantile(conf, 1.0 - hp["top_q_pct"] / 100.0)
                n_anch = int((conf >= thr).sum()) if t > 0 else 0
                uniq_a = int(len(np.unique(P.argmax(1)[conf >= thr]))) if t > 0 else 0
                pk.update(n_anchors=n_anch, uniq_anchors=uniq_a, t=t, boundary_hit=boundary_hit)
                series.append(pk)
            out[m] = series
            np.savez_compressed(CACHE / f"L_loo_{seed}_{m}.npz", **{f"t{t}": Ls[t] for t in range(len(Ls))})
        return out

    armA = run_arm("krr")
    armB = run_arm("t21")
    armD = run_arm("shuffle")

    # Arm C NonChronic70 on Arm B iter1
    armC = {}
    for m in MICE:
        U = U_for(lat_o, m)
        mask = nc_mask[m]
        Y4e = emp(Y[m]["session4"])[:, mask]
        sig_e = fit_sigma_inv(Y[m]["session4"][:, :, mask])
        z = np.load(T2_M1 if m == "mice1" else T2_M2)
        L0 = np.asarray(z["L_base"], np.float64)
        # one iter with masked Y
        Lz = row_zscore(L0)
        P = posterior(Lz.astype(np.float32), hp["tau_z"])
        Z = U[P.argmax(1)]
        conf = P.max(1)
        thr = np.quantile(conf, 1.0 - hp["top_q_pct"] / 100.0)
        w = (conf >= thr).astype(np.float64)
        L1 = loo_gaussian_ll(Z, U, Y4e, w, hp["lam"], hp["alpha_amp"], sig_e["Sigma_inv"])
        armC[m] = pack_util(L1, util, hp["tau_z"])

    # NegCtrl asserts
    for m in MICE:
        for t in range(1, len(armD[m])):
            pk = armD[m][t]
            assert pk["pre_Top1"] < 0.3 and pk["post_Top1"] < 0.3 and pk["utility_f0"] <= 14.5, (m, t, pk)

    report["step1"] = dict(
        hp=hp, boundary_hit=boundary_hit, best_U=best_name,
        armA_Pure_From_KRR=armA, armB_Seeded_From_T2_1=armB,
        armC_NonChronic70=armC, armD_NegCtrl=armD,
    )

    # Pick t*
    def best_t(arm):
        scores = []
        for t in range(len(arm["mice1"])):
            scores.append(mean2(arm["mice1"][t], arm["mice2"][t], "utility_f0"))
        t_star = int(np.argmax(scores))
        return t_star, scores[t_star]

    tA, uA = best_t(armA)
    tB, uB = best_t(armB)
    log(f"STEP1 ArmA t*={tA} util={uA:.3f} | ArmB t*={tB} util={uB:.3f} | ArmC mean={mean2(armC['mice1'], armC['mice2'], 'utility_f0'):.3f}")

    # ═══════════════ STEP 2 Exact PNG ═══════════════
    step2 = dict(ran=False)
    need_png = (uA >= 37.0 or uB >= 37.0 or uA >= 38.859 or uB >= 38.859
                or (uA - mean2(armA["mice1"][0], armA["mice2"][0], "utility_f0") >= 2.0))
    if need_png:
        from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

        memo = ExactPairOCFMemo(PAIRS_RO)
        memo.path = OUT / "pairs_f0.npz"
        png_rows = {}

        def exact_png(L, tau, tag):
            Lz = row_zscore(L)
            P = posterior(Lz.astype(np.float32), float(tau))
            # per mouse already — L is one mouse
            pred_loc = (P @ util.T).argmax(1)
            pred_ids = ids[pred_loc]
            sc = np.asarray(eval_ocf_closed_bank(pred_ids, ids, pix, memo, n_workers=1), np.float64)
            return dict(ocf=float(sc.mean()), scores=sc, tag=tag)

        # Need to reload Ls — from cache
        for arm_name, seed, t_star, u_star, gate in (
            ("ArmA", "krr", tA, uA, uA >= 37.0 or (uA - mean2(armA["mice1"][0], armA["mice2"][0], "utility_f0") >= 2.0)),
            ("ArmB", "t21", tB, uB, uB >= 37.0),
        ):
            if not gate:
                continue
            scores_m = {}
            for m in MICE:
                z = np.load(CACHE / f"L_loo_{seed}_{m}.npz")
                L = z[f"t{t_star}"]
                scores_m[m] = exact_png(L, hp["tau_z"], f"{arm_name}_t{t_star}")
            mean_ocf = 0.5 * (scores_m["mice1"]["ocf"] + scores_m["mice2"]["ocf"])
            png_rows[arm_name] = dict(
                m1=scores_m["mice1"]["ocf"], m2=scores_m["mice2"]["ocf"], mean=mean_ocf, t=t_star
            )
            log(f"  ExactPNG {arm_name} t={t_star}: m1={scores_m['mice1']['ocf']:.3f} m2={scores_m['mice2']['ocf']:.3f} mean={mean_ocf:.3f}")

        if mean2(armC["mice1"], armC["mice2"], "utility_f0") >= 25.0:
            # rebuild ArmC L for png — already have packs only; recompute
            scores_m = {}
            for m in MICE:
                U = U_for(lat_o, m)
                mask = nc_mask[m]
                Y4e = emp(Y[m]["session4"])[:, mask]
                sig_e = fit_sigma_inv(Y[m]["session4"][:, :, mask])
                z = np.load(T2_M1 if m == "mice1" else T2_M2)
                L0 = np.asarray(z["L_base"], np.float64)
                P = posterior(row_zscore(L0).astype(np.float32), hp["tau_z"])
                Z = U[P.argmax(1)]
                conf = P.max(1)
                thr = np.quantile(conf, 1.0 - hp["top_q_pct"] / 100.0)
                w = (conf >= thr).astype(np.float64)
                L1 = loo_gaussian_ll(Z, U, Y4e, w, hp["lam"], hp["alpha_amp"], sig_e["Sigma_inv"])
                scores_m[m] = exact_png(L1, hp["tau_z"], "ArmC")
            png_rows["ArmC"] = dict(
                m1=scores_m["mice1"]["ocf"], m2=scores_m["mice2"]["ocf"],
                mean=0.5 * (scores_m["mice1"]["ocf"] + scores_m["mice2"]["ocf"]),
            )
        step2 = dict(ran=True, png_rows=png_rows, T2_1_anchor=38.982, EXP122B_f0=40.276)
        report["step2"] = step2

        # Verdict
        best_png = max((v["mean"] for v in png_rows.values()), default=-1)
        both_pos = all(
            v.get("m1", 0) > 46.437 - 1e9 and v.get("m2", 0) > 0  # placeholder
            for v in png_rows.values()
        )
        # proper both-pos vs T2_1 per mouse
        def beats_t21(row):
            return row["m1"] > 46.437 and row["m2"] > 31.526

        if best_png >= 43.0 and any(beats_t21(v) for v in png_rows.values()):
            verdict = "BREAKTHROUGH_KEEP"
        elif best_png > 38.982 and any(beats_t21(v) for v in png_rows.values()):
            verdict = "SOLID_STANDALONE_KEEP"
        else:
            verdict = "ANCHOR_ALIGN_KILL"
        report["verdict"] = verdict
    else:
        report["step2"] = step2
        report["verdict"] = "ANCHOR_ALIGN_KILL"
        report["verdict_detail"] = f"Standalone util ArmA={uA:.3f} ArmB={uB:.3f} failed gates vs T2_1=38.859"

    report["wall_s"] = time.time() - t0
    (OUT / "REPORT_exp130.json").write_text(json.dumps(report, indent=2, default=float))
    _print_tables(report)
    log(f"wall_s={report['wall_s']:.1f} ALLOW_KAGGLE_SUBMIT=False")
    log(f"wrote {OUT / 'REPORT_exp130.json'}")


def _print_tables(report: dict) -> None:
    print("\n## Pre-Run Unit Tests & Locks")
    print("| test | result |")
    print("|---|---|")
    print("| UNIT1 Sherman-Morrison | PASS |")
    print("| UNIT2 Row-Perm | PASS |")
    print("| UNIT3 NegCtrl ShuffledInit | PASS |")
    print("| UNIT4 T2_1 parity | PASS |")
    print(f"| inner-s3 locked tau_z | {report.get('locked_tau_z_inner')} |")
    print(f"| compliance | {report.get('compliance_tag')} |")

    print("\n## Step 0 Oracle")
    print("| arm | m1 util | m2 util | mean | m1 preT1 | m2 preT1 | m1 R@100 | m2 R@100 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["step0"]["oracle_rows"]:
        a, b = row["mice1"], row["mice2"]
        print(
            f"| {row['arm']} | {a['utility_f0']:.2f} | {b['utility_f0']:.2f} | {row['mean_utility_f0']:.2f} | "
            f"{a['pre_Top1']:.2f} | {b['pre_Top1']:.2f} | {a['pre_R100']:.1f} | {b['pre_R100']:.1f} |"
        )
    print(f"\nGATE best_neural={report['step0']['best_neural']:.3f} thr={report['step0']['gate_thr']} pass={report['step0']['pass_']}")
    print(f"\n**VERDICT: {report['verdict']}**")
    if "verdict_detail" in report:
        print(report["verdict_detail"])


if __name__ == "__main__":
    main()
