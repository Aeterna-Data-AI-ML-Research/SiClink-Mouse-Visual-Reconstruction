#!/usr/bin/env python3
"""EXP116_QAP_RSA_LEAP — rotation-invariant zero-diag RSA / QAP. CPU, zero training.

Step 0 is an unlabeled RSM oracle (P=I). Step 1 runs only if that oracle clears the gate.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter

from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import signed_templates
from scripts.exp50_temporal_filters import project, time_bank, time_components
from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import glyph_features, sqdist
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds

# Reuse EXP108's unlabeled s4 GEVP verbatim.
from scripts.run_exp108_gm_final import s4_native_gevp

OUT = ROOT / "runs/exp116_qap_rsa"
CACHE = ROOT / ".cache_tmp/exp116_qap_rsa"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
T21_TARGET = {"mice1": 48.837, "mice2": 35.249, "mean": 42.043}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e116] {msg}", flush=True)


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (np.floating, float)):
        v = float(o)
        if np.isnan(v):
            return None
        return v
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (list, tuple)):
        return [clean(x) for x in o]
    return o


def assert_zero_diag(M: np.ndarray) -> None:
    assert np.max(np.abs(np.diag(M))) == 0.0, float(np.max(np.abs(np.diag(M))))


def double_center_zero(M: np.ndarray) -> np.ndarray:
    """Off-diagonal double-center, then re-zero the diagonal."""
    M = np.asarray(M, np.float64).copy()
    np.fill_diagonal(M, 0.0)
    M = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
    np.fill_diagonal(M, 0.0)
    assert_zero_diag(M)
    return M


def r_split_2v2(X: np.ndarray) -> np.ndarray:
    """Unlabeled split-half reliability per feature. X (G,R,D), R>=4."""
    assert X.shape[1] >= 4

    def corr(ia, ib):
        a = X[:, ia].mean(1)
        b = X[:, ib].mean(1)
        a = a - a.mean(0)
        b = b - b.mean(0)
        return (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12)

    r = 0.5 * (corr([0, 1], [2, 3]) + corr([0, 2], [1, 3]))
    return np.clip(np.nan_to_num(r, nan=0.0), 0.01, 1.0)


def sigma_inv_sqrt(X_reps: np.ndarray) -> np.ndarray:
    """Σ^{-1/2} from unlabeled within-rep residuals. X_reps (G,R,D)."""
    G, R, D = X_reps.shape
    m = X_reps.mean(1)
    e = (X_reps - m[:, None]).reshape(-1, D)
    c = (e.T @ e) / (G * (R - 1))
    diag = np.diag(c).copy()
    reg = max(0.025, 0.2 * float(np.median(diag)))
    c = 0.55 * c + 0.45 * np.diag(diag) + reg * np.eye(D)
    w, V = eigh(0.5 * (c + c.T))
    w = np.clip(w, 1e-6, None)
    return (V * (1.0 / np.sqrt(w))) @ V.T


def whiten_mean(X_reps: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Glyph-mean features, reliability-weighted, then Σ^{-1/2}. Returns (G,D)."""
    X = np.asarray(X_reps, np.float64)
    if w is None:
        w = r_split_2v2(X) ** 0.375
    Xw = X * w.reshape(1, 1, -1)
    W = sigma_inv_sqrt(Xw)
    mu = Xw.mean((0, 1))
    return (Xw.mean(1) - mu) @ W


def build_unlabeled_target_rsm(X_target: np.ndarray, mode: str = "cos") -> np.ndarray:
    """Pairwise RSM from target-day repeats only. ZERO labels, ZERO source-day units.

    X_target: (G, R, D) unlabeled counts/features. mode in {'cos','dot'}.
    """
    assert X_target.ndim == 3 and X_target.shape[1] >= 2
    Z = whiten_mean(X_target)  # fit Σ and reliability on this tensor alone
    if mode == "cos":
        Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
        A = Z @ Z.T
    elif mode == "dot":
        Z = Z - Z.mean(0, keepdims=True)
        A = Z @ Z.T
    else:
        raise ValueError(mode)
    return double_center_zero(A)


def zero_diag_qap_grad(A: np.ndarray, P: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Relational gradient A @ P @ B.T. Query i cannot vote for itself (zero diags)."""
    assert_zero_diag(A)
    assert_zero_diag(B)
    return A @ P @ B.T


def _row_softmax(score: np.ndarray, temperature: float) -> np.ndarray:
    x = score - score.max(1, keepdims=True)
    scale = max(float(np.median(np.std(score, axis=1))) * temperature, 1e-5)
    e = np.exp(np.clip(x / scale, -60.0, 0.0))
    return e / np.maximum(e.sum(1, keepdims=True), 1e-30)


def _norm(M: np.ndarray) -> np.ndarray:
    return (M - M.mean()) / (np.std(M) + 1e-8)


def fgw_score(L_unary: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float = 0.5, tau: float = 0.17) -> np.ndarray:
    """One-shot fused score. Row-softmax P so a row permutation of (L,A) permutes rows of L."""
    assert_zero_diag(A)
    assert_zero_diag(B)
    P = _row_softmax(L_unary, tau)
    quad = zero_diag_qap_grad(A, P, B)
    return (1.0 - alpha) * _norm(L_unary) + alpha * _norm(quad)


def fgw_solve(L_unary, A, B, alpha: float, n_iter: int, tau: float = 0.17, eta: float = 0.5) -> np.ndarray:
    """Damped Frank-Wolfe entropic FGW. Returns the last fused logit matrix G."""
    assert_zero_diag(A)
    assert_zero_diag(B)
    if alpha == 0.0 or n_iter == 0:
        return np.asarray(L_unary, np.float64)
    P = posterior(np.asarray(L_unary, np.float32), tau).astype(np.float64)
    G = _norm(L_unary)
    for _ in range(int(n_iter)):
        quad = zero_diag_qap_grad(A, P, B)
        G = (1.0 - alpha) * _norm(L_unary) + alpha * _norm(quad)
        P_next = posterior(np.asarray(G, np.float32), tau).astype(np.float64)
        P = (1.0 - eta) * P + eta * P_next
    return G


def rsm_from_Z(Z: np.ndarray, mode: str) -> np.ndarray:
    Z = np.asarray(Z, np.float64)
    if mode == "cos":
        Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
        A = Z @ Z.T
    elif mode == "dot":
        Z = Z - Z.mean(0, keepdims=True)
        A = Z @ Z.T
    else:
        raise ValueError(mode)
    return double_center_zero(A)


def corr_offdiag(A: np.ndarray, B: np.ndarray) -> float:
    iu = np.triu_indices(len(A), 1)
    a = A[iu]
    b = B[iu]
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def topk(L, yloc=None):
    if yloc is None:
        yloc = np.arange(L.shape[0])
    order = np.argsort(-L, 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R20_pct": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
        "R100_pct": float((order[:, : min(100, L.shape[1])] == yloc[:, None]).any(1).mean() * 100),
    }


def hybrid_closed(L, ids, util, S, tau):
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred_loc = (P @ util.T).argmax(1)
    pred = ids[pred_loc]
    return float(S[pred, ids].mean()), pred, pred_loc


def hybrid_ids(L, gt_ids, S, tau):
    """Square posterior argmax, then S lookup on global glyph ids (Task 1, no 2408 utility)."""
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred_loc = P.argmax(1)
    pred = gt_ids[pred_loc]
    return float(S[pred, gt_ids].mean()), pred, pred_loc


def score_L(L, tau, ids, util, S, task1=False):
    Ln = L - L.mean(1, keepdims=True)
    tk = topk(Ln)
    if task1:
        h, pred, ploc = hybrid_ids(L, ids, S, tau)
    else:
        h, pred, ploc = hybrid_closed(L, ids, util, S, tau)
    tk["Top1_post_pct"] = float((ploc == np.arange(len(ploc))).mean() * 100)
    tk["hybrid_S"] = h
    return tk


def featurize_session(raw: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """raw (G,R,U,25) + filt (U,8,3) → X (G,R,9U) Anscombe + GEVP. No labels."""
    G, R, U, _ = raw.shape
    profile = raw.reshape(-1, U, raw.shape[-1]).mean(0)
    regular, temporal = time_bank(raw, profile)
    temporal = temporal.reshape(G, R, U, 8)
    xt = project(temporal, filt)
    ans = 2.0 * np.sqrt(np.maximum(regular, 0.0) + 0.375)
    mu = ans.mean((0, 1), keepdims=True)
    sd = np.maximum(ans.std((0, 1), keepdims=True), 1e-4)
    ans_n = (ans - mu) / sd
    return np.concatenate([xt, ans_n], axis=-1).astype(np.float64)


def fit_filt_sessions(raws: list[np.ndarray]) -> np.ndarray:
    days = []
    for raw in raws:
        G, R, U, _ = raw.shape
        profile = raw.reshape(-1, U, raw.shape[-1]).mean(0)
        _, temporal = time_bank(raw, profile)
        days.append(temporal.reshape(G, R, U, 8))
    if len(raws) == 1 and raws[0].shape[1] == 4:
        return s4_native_gevp(days[0])
    return time_components(days, task="t3")


def rich_features(bank: np.ndarray) -> np.ndarray:
    coarse = gaussian_filter(bank, (0, 4, 4))[:, 4::8, 4::8].reshape(len(bank), -1)
    out = [glyph_features(bank), coarse]
    xx, xy, yy = [gaussian_filter(bank, (0, 4, 4), order=o) for o in ((0, 2, 0), (0, 1, 1), (0, 0, 2))]
    for a in np.arange(4) * np.pi / 4:
        c, s = np.cos(a), np.sin(a)
        v = c * c * xx + 2 * s * c * xy + s * s * yy
        out.append(gaussian_filter(v * v, (0, 6, 6))[:, 4::8, 4::8].reshape(len(bank), -1))
    return np.concatenate(out, axis=1)


def visual_kernel(pix_bin: np.ndarray) -> np.ndarray:
    f = rich_features(pix_bin.astype(np.float64))
    f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    d = sqdist(f, f)
    gamma = 1.0 / (2.0 * np.median(d))
    return np.exp(-gamma * d).astype(np.float64)


def load_train_block(root, entry):
    d = load_block(root / entry["path"], entry["n_units"], windows=[(i, i + 1) for i in range(25)])
    bins = d["X"].reshape(-1, entry["n_units"], 25)
    order = np.lexsort((d["ids"].astype(str), d["y"]))
    assert np.array_equal(d["y"][order], np.repeat(np.arange(2748), 4))
    return bins[order].reshape(2748, 4, entry["n_units"], 25)


def main():
    t_all = time.time()
    report = dict(experiment="EXP116_QAP_RSA_LEAP", ALLOW_KAGGLE_SUBMIT=False)
    print("=== PRE-RUN CODE PRINT (<=35 lines) ===", flush=True)
    print_snip(Path(__file__), "def build_unlabeled_target_rsm", 22, "(a) unlabeled target RSM")
    print_snip(Path(__file__), "def zero_diag_qap_grad", 6, "(b) zero_diag_qap_grad")
    print_snip(Path(__file__), "def fgw_solve", 16, "(c) fgw_solve")

    rng = np.random.default_rng(0)
    # Rotation invariance of the cosine RSM
    Zt = rng.normal(size=(48, 16))
    Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    assert np.allclose(Q.T @ Q, np.eye(16), atol=1e-8)

    def rsm_rot(Z):
        Z = Z - Z.mean(0, keepdims=True)
        Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
        A = Z @ Z.T
        np.fill_diagonal(A, 0.0)
        return A

    rot_err = float(np.max(np.abs(rsm_rot(Zt @ Q) - rsm_rot(Zt))))
    assert rot_err < 1e-5, rot_err
    log(f"GATE rotation_invariance_err={rot_err:.3e}")

    # Row-permutation gate on fgw_score
    n = 36
    Lu = rng.normal(size=(n, n))
    A0 = double_center_zero(rng.normal(size=(n, n)))
    B0 = double_center_zero(rng.normal(size=(n, n)))
    perm = rng.permutation(n)
    L_orig = fgw_score(Lu, A0, B0)
    L_perm = fgw_score(Lu[perm], A0[perm][:, perm], B0)
    row_err = float(np.max(np.abs(L_perm - L_orig[perm])))
    assert row_err < 1e-4, row_err
    log(f"GATE row_perm_err={row_err:.3e} diag_zero_assert=PASS")

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    unseen = ids_f.unseen.astype(np.int64)
    assert len(ids) == 2408 and len(unseen) == 340

    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]
    assert S.shape[0] == 2748, S.shape
    oof = np.load(ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0.npz")
    assert np.array_equal(oof["ids"].astype(np.int64), ids)
    ker = {k: np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)[k] for k in ("K_tt", "K_ct", "K_inv", "lam")}
    K_tt = np.asarray(ker["K_tt"], np.float64)
    hyb = {}
    for m in MICE:
        h, _, _ = hybrid_closed(np.asarray(oof[f"L_base_{m}"], np.float64), ids, util, S, 0.17)
        hyb[m] = h
        assert abs(h - T21_TARGET[m]) < 0.05, (m, h)
        log(f"T2_1 parity {m}={h:.3f}")
    t21_mean = float(np.mean([hyb[m] for m in MICE]))
    assert abs(t21_mean - T21_TARGET["mean"]) < 0.05, t21_mean
    report["gates"] = dict(
        rotation_invariance_err=rot_err,
        diag_zero_assert="PASS",
        row_perm_err=row_err,
        T2_1_parity=hyb,
        T2_1_mean=t21_mean,
    )

    zraw = np.load(ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz")
    raw = {m: [zraw[f"{m}_s{i}"] for i in range(4)] for m in MICE}
    y9z = np.load(ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz")

    log("Building unlabeled whitened geometry (s4 / s1..s3 / krr)…")
    Z = {m: {} for m in MICE}
    for m in MICE:
        t0 = time.time()
        raw_s4 = raw[m][3]
        G, R, U, _ = raw_s4.shape
        prof = raw_s4.reshape(-1, U, 25).mean(0)
        _, tflat = time_bank(raw_s4, prof)
        filt_s4 = s4_native_gevp(tflat.reshape(G, R, U, 8))
        X_s4 = featurize_session(raw_s4, filt_s4)
        Z[m]["s4"] = whiten_mean(X_s4)
        # source s1..s3, 12 reps, filters fit without s4
        raw_src = [raw[m][s] for s in range(3)]
        filt_src = fit_filt_sessions(raw_src)
        Xs = [featurize_session(raw[m][s], filt_src) for s in range(3)]
        X_src = np.concatenate(Xs, 1)  # G,12,D
        Z[m]["src"] = whiten_mean(X_src)
        # KRR templates in the Y9 basis, whitened by s1..s3 within-rep Σ
        sw = np.asarray(y9z[f"{m}_sqrt_w"], np.float64)  # already r_tr**0.375
        Yreps = np.concatenate([y9z[f"{m}_s{s}"] for s in range(3)], 1)  # G,12,U,9
        Yflat = Yreps.reshape(G, 12, -1).astype(np.float64) * sw.reshape(1, 1, -1)
        emp = Yflat.mean(1)
        T_krr = signed_templates(emp, {"K_tt": K_tt, "K_inv": np.asarray(ker["K_inv"], np.float64), "K_ct": np.asarray(ker["K_ct"], np.float64)})[0]
        W = sigma_inv_sqrt(Yflat)
        Z[m]["krr"] = (T_krr - T_krr.mean(0)) @ W
        # Task3: s1 rep 3, Σ/reliability from reps 0..2 of s1 only
        raw_s1 = raw[m][0]
        filt_s1 = s4_native_gevp(
            time_bank(raw_s1, raw_s1.reshape(-1, raw_s1.shape[2], 25).mean(0))[1].reshape(G, 4, raw_s1.shape[2], 8)
        )
        X_s1 = featurize_session(raw_s1, filt_s1)
        # reliability + Σ from the 4 unlabeled s1 reps; the RSM uses rep 3 only
        Xw = X_s1 * (r_split_2v2(X_s1) ** 0.375).reshape(1, 1, -1)
        W1 = sigma_inv_sqrt(Xw)
        mu1 = Xw.mean((0, 1))
        Z[m]["s1rep3"] = (Xw[:, 3] - mu1) @ W1
        log(f"  {m} Z s4/src/krr/s1rep3 in {time.time()-t0:.1f}s D={Z[m]['s4'].shape[1]}")

    B_vis = double_center_zero(K_tt.copy())
    log(f"B_vis offdiag |mean|={np.abs(B_vis[np.triu_indices(len(B_vis),1)]).mean():.4f}")

    def pack(task, a_mode, b_mode, rows):
        m1, m2 = rows["mice1"], rows["mice2"]
        return dict(
            task=task,
            A_mode=a_mode,
            B_mode=b_mode,
            mice1=m1,
            mice2=m2,
            mean_hS=0.5 * (m1["hybrid_S"] + m2["hybrid_S"]),
        )

    print("\n=== STEP0 Zero-identity LOO-RSA oracle (P=I, zero unary) ===", flush=True)
    rows = []
    # T2
    A_cache = {}
    B_cache = {}
    for m in MICE:
        A_cache[m] = {
            "A_s4_cos": rsm_from_Z(Z[m]["s4"], "cos"),
            "A_s4_dot": rsm_from_Z(Z[m]["s4"], "dot"),
        }
        B_cache[m] = {
            "B_src_emp": rsm_from_Z(Z[m]["src"], "dot"),
            "B_src_krr": rsm_from_Z(Z[m]["krr"], "dot"),
            "B_vis": B_vis,
        }
    other = {"mice1": "mice2", "mice2": "mice1"}
    for m in MICE:
        B_cache[m]["B_cross_mouse"] = rsm_from_Z(Z[other[m]]["src"], "dot")

    best_t2 = None
    for a_mode in ("A_s4_cos", "A_s4_dot"):
        for b_mode in ("B_src_emp", "B_src_krr", "B_vis", "B_cross_mouse"):
            cell = {}
            for m in MICE:
                A = A_cache[m][a_mode]
                B = B_cache[m][b_mode]
                assert_zero_diag(A)
                assert_zero_diag(B)
                L = zero_diag_qap_grad(A, np.eye(len(A)), B)
                sc = score_L(L, 0.17, ids, util, S, task1=False)
                sc["corr"] = corr_offdiag(A, B)
                cell[m] = sc
                log(
                    f"T2 {m} {a_mode}/{b_mode} corr={sc['corr']:+.3f} "
                    f"T1={sc['Top1_pct']:.2f} R20={sc['R20_pct']:.1f} R100={sc['R100_pct']:.1f} hS={sc['hybrid_S']:.2f}"
                )
            rec = pack("T2_s4", a_mode, b_mode, cell)
            # gate bit filled after we know the global best rule per row
            rec["STEP0_GATE"] = "PENDING"
            rows.append(rec)
            if best_t2 is None or rec["mean_hS"] > best_t2["mean_hS"]:
                best_t2 = rec

    # Shuffled-B negative control on the best T2 pair (same spectrum, P=I)
    m = "mice1"
    A = A_cache[m][best_t2["A_mode"]]
    B = B_cache[m][best_t2["B_mode"]]
    perm_b = np.random.default_rng(0).permutation(len(B))
    B_shuf = B[perm_b][:, perm_b]
    assert_zero_diag(B_shuf)
    L_shuf = zero_diag_qap_grad(A, np.eye(len(A)), B_shuf)
    h_shuf, _, _ = hybrid_closed(L_shuf, ids, util, S, 0.17)
    # also mice2
    A2 = A_cache["mice2"][best_t2["A_mode"]]
    B2 = B_cache["mice2"][best_t2["B_mode"]]
    B2s = B2[perm_b][:, perm_b]
    h_shuf2, _, _ = hybrid_closed(zero_diag_qap_grad(A2, np.eye(len(A2)), B2s), ids, util, S, 0.17)
    h_shuf_mean = 0.5 * (h_shuf + h_shuf2)
    log(f"B_shuf NegCtrl hS m1={h_shuf:.2f} m2={h_shuf2:.2f} mean={h_shuf_mean:.2f}")
    report["gates"]["B_shuf_NegCtrl_hS"] = dict(mice1=h_shuf, mice2=h_shuf2, mean=h_shuf_mean)
    assert h_shuf <= 20.0 and h_shuf2 <= 20.0, (h_shuf, h_shuf2)

    # Task 1 — load 340 unseen glyphs (not in the seen-only raw cache)
    log("Loading Task1 fold-0 unseen neural (340 glyphs, s1..s3)…")
    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    img = np.load(root / "train/pictures.npz")["images"]
    pix_u = ((img[unseen] >= 128).astype(np.float64))
    K_u = visual_kernel(pix_u)
    B_vis_u = double_center_zero(K_u)
    unseen_raw = {}
    for m in MICE:
        cubes = []
        for s in range(1, 4):
            e = next(
                x
                for x in blocks
                if x["split"] == "train" and x["mouse"] == m and x["session"] == f"session{s}"
            )
            full = load_train_block(root, e)
            cubes.append(full[unseen].astype(np.float32))
            del full
            log(f"  loaded {m} session{s} unseen {cubes[-1].shape}")
        unseen_raw[m] = cubes

    for m in MICE:
        # R=4: session 0 only
        filt4 = fit_filt_sessions([unseen_raw[m][0]])
        X4 = featurize_session(unseen_raw[m][0], filt4)
        Z4 = whiten_mean(X4)
        # R=12: s1..s3
        filt12 = fit_filt_sessions(unseen_raw[m])
        X12 = np.concatenate([featurize_session(unseen_raw[m][s], filt12) for s in range(3)], 1)
        Z12 = whiten_mean(X12)
        Z[m]["t1_r4"] = Z4
        Z[m]["t1_r12"] = Z12

    for a_name, zkey in (("A_T1_R4", "t1_r4"), ("A_T1_R12", "t1_r12")):
        cell = {}
        for m in MICE:
            A = rsm_from_Z(Z[m][zkey], "cos")
            assert_zero_diag(A)
            assert_zero_diag(B_vis_u)
            L = zero_diag_qap_grad(A, np.eye(len(A)), B_vis_u)
            sc = score_L(L, 0.22, unseen, util, S, task1=True)
            sc["corr"] = corr_offdiag(A, B_vis_u)
            cell[m] = sc
            log(
                f"T1 {m} {a_name}/B_vis corr={sc['corr']:+.3f} "
                f"T1={sc['Top1_pct']:.2f} R20={sc['R20_pct']:.1f} R100={sc['R100_pct']:.1f} hS={sc['hybrid_S']:.2f}"
            )
        rec = pack("T1_f0", a_name, "B_vis", cell)
        rec["STEP0_GATE"] = "PENDING"
        rows.append(rec)

    # Task 3 single trial
    cell = {}
    for m in MICE:
        A = rsm_from_Z(Z[m]["s1rep3"], "dot")
        B = B_cache[m]["B_src_emp"]
        assert_zero_diag(A)
        assert_zero_diag(B)
        L = zero_diag_qap_grad(A, np.eye(len(A)), B)
        sc = score_L(L, 0.20, ids, util, S, task1=False)
        sc["corr"] = corr_offdiag(A, B)
        cell[m] = sc
        log(
            f"T3 {m} A_s1_rep3/B_src_emp corr={sc['corr']:+.3f} "
            f"T1={sc['Top1_pct']:.2f} R100={sc['R100_pct']:.1f} hS={sc['hybrid_S']:.2f}"
        )
    rec = pack("T3_s1_R1", "A_s1_rep3", "B_src_emp", cell)
    rec["STEP0_GATE"] = "PENDING"
    rows.append(rec)

    def t2_pass(rec) -> bool:
        m1, m2 = rec["mice1"], rec["mice2"]
        return (m1["hybrid_S"] >= 35.0 and m1["R100_pct"] >= 75.0) or (
            m2["hybrid_S"] >= 35.0 and m2["R100_pct"] >= 55.0
        )

    t2_ok = False
    t1_ok = False
    for rec in rows:
        if rec["task"] == "T2_s4":
            ok = t2_pass(rec)
            t2_ok = t2_ok or ok
            rec["STEP0_GATE"] = "PASS" if ok else "FAIL"
        elif rec["task"] == "T1_f0" and rec["A_mode"] == "A_T1_R12":
            ok = rec["mean_hS"] >= 55.0
            t1_ok = ok
            rec["STEP0_GATE"] = "PASS" if ok else "FAIL"
        elif rec["task"] == "T1_f0":
            rec["STEP0_GATE"] = "n/a"
        else:
            rec["STEP0_GATE"] = "n/a"

    report["step0"] = rows
    report["step0_gate"] = dict(t2_ok=t2_ok, t1_r12_ok=t1_ok)
    gate_open = bool(t2_ok or t1_ok)
    log(f"STEP0 gate t2_ok={t2_ok} t1_r12_ok={t1_ok}")

    if not gate_open:
        report["verdict"] = "STEP0_RSA_ORACLE_KILL"
        report["wall"] = time.time() - t_all
        report["step1"] = None
        outp = OUT / "REPORT_exp116_qap.json"
        outp.write_text(json.dumps(clean(report), indent=2))
        print_tables(report)
        print(f"\nVERDICT = STEP0_RSA_ORACLE_KILL", flush=True)
        print(f"wall={report['wall']:.1f}s ALLOW_KAGGLE_SUBMIT=False", flush=True)
        print(f"wrote {outp}", flush=True)
        return

    # ── Step 1 ──
    print("\n=== STEP1 Seeded QAP / FGW (inner s1,s3 → s2 lock) ===", flush=True)
    from siclink.exp111_fold0_standalone.ll import build_A_unlabeled, exact_quad_ll

    step1_rows = []
    # Inner geometry: source = sessions {0,2}, query = session 1. No s4.
    Zin = {m: {} for m in MICE}
    for m in MICE:
        raw_in = [raw[m][s] for s in (0, 2)]
        filt_in = fit_filt_sessions(raw_in)
        X_in = np.concatenate([featurize_session(raw[m][s], filt_in) for s in (0, 2)], 1)
        X_q = featurize_session(raw[m][1], filt_in)
        Zin[m]["src"] = whiten_mean(X_in)
        Zin[m]["s2"] = whiten_mean(X_q)
        G = raw[m][0].shape[0]
        sw = np.asarray(y9z[f"{m}_sqrt_w"], np.float64)
        Yflat = np.concatenate([y9z[f"{m}_s{s}"] for s in (0, 2)], 1).reshape(G, 8, -1).astype(np.float64)
        Yflat = Yflat * sw.reshape(1, 1, -1)
        emp = Yflat.mean(1)
        T_krr = signed_templates(
            emp,
            {"K_tt": K_tt, "K_inv": np.asarray(ker["K_inv"], np.float64), "K_ct": np.asarray(ker["K_ct"], np.float64)},
        )[0]
        Zin[m]["krr"] = (T_krr - T_krr.mean(0)) @ sigma_inv_sqrt(Yflat)

    # Unary inits on the INNER query (s2), built without s4.
    L_init_inner = {}
    for m in MICE:
        # alpha=0 anchor: first-order whitened dot (unit-aligned). Used only as unary, not as the RSA score.
        L_init_inner[("dot", m)] = Zin[m]["s2"] @ Zin[m]["src"].T
    # EXP114 quad unary from saved seeds, s2 Y9 query vs mean template.
    mus = {m: [] for m in MICE}
    for seed in range(114, 119):
        zp = np.load(ROOT / ".cache_tmp/exp114_dual_twin" / f"seed_{seed}.npz")
        for m, k in (("mice1", "m1"), ("mice2", "m2")):
            mus[m].append(zp[f"mu_9u_{k}"])
    for m in MICE:
        mu = np.mean(mus[m], 0).reshape(len(ids), -1).astype(np.float64)
        sw = np.asarray(y9z[f"{m}_sqrt_w"], np.float64)
        Ys2 = y9z[f"{m}_s1"].reshape(len(ids), 4, -1).astype(np.float64) * sw
        Q = Ys2.mean(1)
        Aprec = build_A_unlabeled(Ys2)
        L_init_inner[("EXP114", m)] = exact_quad_ll(Q, mu * sw, Aprec)
        Ys4 = y9z[f"{m}_s3"].reshape(len(ids), 4, -1).astype(np.float64) * sw
        L_base_s4 = {}
        L_base_s4[m] = exact_quad_ll(Ys4.mean(1), mu * sw, build_A_unlabeled(Ys4))
    # stash s4 EXP114 unary
    L_exp114_s4 = {m: exact_quad_ll(
        (y9z[f"{m}_s3"].reshape(len(ids), 4, -1).astype(np.float64) * np.asarray(y9z[f"{m}_sqrt_w"], np.float64)).mean(1),
        np.mean(mus[m], 0).reshape(len(ids), -1) * np.asarray(y9z[f"{m}_sqrt_w"], np.float64),
        build_A_unlabeled(y9z[f"{m}_s3"].reshape(len(ids), 4, -1).astype(np.float64) * np.asarray(y9z[f"{m}_sqrt_w"], np.float64)),
    ) for m in MICE}
    L_t21 = {m: np.asarray(oof[f"L_base_{m}"], np.float64) for m in MICE}

    Amodes = ("cos", "dot")
    Bmodes = ("B_src_emp", "B_src_krr", "B_vis", "B_cross_mouse")

    def inner_AB(m, a_mode, b_mode):
        A = rsm_from_Z(Zin[m]["s2"], a_mode)
        if b_mode == "B_src_emp":
            B = rsm_from_Z(Zin[m]["src"], "dot")
        elif b_mode == "B_src_krr":
            B = rsm_from_Z(Zin[m]["krr"], "dot")
        elif b_mode == "B_vis":
            B = B_vis
        else:
            B = rsm_from_Z(Zin[other[m]]["src"], "dot")
        return A, B

    # Lock (A,B) and (alpha, n_iter) on inner hybrid of FGW with the dot unary (includes alpha=0).
    alphas = (0.0, 0.15, 0.30, 0.50, 0.70, 0.85)
    niters = (1, 3, 8, 15)
    best_lock = None
    for a_mode in Amodes:
        for b_mode in Bmodes:
            for alpha in alphas:
                for n_iter in niters:
                    hs = []
                    for m in MICE:
                        A, B = inner_AB(m, a_mode, b_mode)
                        G = fgw_solve(L_init_inner[("dot", m)], A, B, alpha, n_iter, tau=0.17)
                        hs.append(score_L(G, 0.17, ids, util, S)["hybrid_S"])
                    mean_h = float(np.mean(hs))
                    rec = dict(A_mode=a_mode, B_mode=b_mode, alpha=alpha, n_iter=n_iter, mean_hS=mean_h)
                    if best_lock is None or mean_h > best_lock["mean_hS"]:
                        best_lock = rec
                    if alpha == 0.0 and n_iter == 1:
                        log(f"  inner α=0 {a_mode}/{b_mode} hS={mean_h:.2f}")
    log(f"locked {best_lock}")
    # alpha=0 reference on the locked geometry
    a_star, b_star = best_lock["A_mode"], best_lock["B_mode"]
    alpha0_inner = []
    for m in MICE:
        A, B = inner_AB(m, a_star, b_star)
        G0 = fgw_solve(L_init_inner[("dot", m)], A, B, 0.0, 1, tau=0.17)
        alpha0_inner.append(score_L(G0, 0.17, ids, util, S)["hybrid_S"])
    log(f"inner α=0 on locked pair mean_hS={np.mean(alpha0_inner):.2f}")

    def outer_eval(name, L_by_mouse):
        cell = {}
        cell0 = {}
        for m in MICE:
            A = A_cache[m]["A_s4_cos" if a_star == "cos" else "A_s4_dot"]
            B = B_cache[m][b_star]
            # pure relational
            P0 = posterior(np.asarray(L_by_mouse[m], np.float32), 0.17).astype(np.float64)
            L_pure = zero_diag_qap_grad(A, P0, B)
            # shuffled control
            perm_b = np.random.default_rng(1).permutation(len(B))
            hsh, _, _ = hybrid_closed(zero_diag_qap_grad(A, P0, B[perm_b][:, perm_b]), ids, util, S, 0.17)
            assert hsh <= 20.0, (name, m, hsh)
            sc_pure = score_L(L_pure, 0.17, ids, util, S)
            G0 = fgw_solve(L_by_mouse[m], A, B, 0.0, 1, tau=0.17)
            G = fgw_solve(L_by_mouse[m], A, B, best_lock["alpha"], best_lock["n_iter"], tau=0.17)
            sc0 = score_L(G0, 0.17, ids, util, S)
            sc = score_L(G, 0.17, ids, util, S)
            sc["delta_vs_alpha0"] = sc["hybrid_S"] - sc0["hybrid_S"]
            sc["pure_hS"] = sc_pure["hybrid_S"]
            sc["shuf_hS"] = hsh
            cell[m] = sc
            cell0[m] = sc0
            log(
                f"outer {name} {m} pure={sc_pure['hybrid_S']:.2f} α0={sc0['hybrid_S']:.2f} "
                f"FGW={sc['hybrid_S']:.2f} Δ={sc['delta_vs_alpha0']:+.2f} shuf={hsh:.2f}"
            )
        return cell, cell0

    exp_cell, exp_a0 = outer_eval("EXP114", L_exp114_s4)
    t21_cell, t21_a0 = outer_eval("T2_1", L_t21)
    step1_rows.append(dict(init="EXP114", arm="FGW", lock=best_lock, mice=exp_cell, alpha0=exp_a0))
    step1_rows.append(dict(init="T2_1", arm="FGW", lock=best_lock, mice=t21_cell, alpha0=t21_a0))

    def mean_h(cell):
        return 0.5 * (cell["mice1"]["hybrid_S"] + cell["mice2"]["hybrid_S"])

    beat = (mean_h(exp_cell) >= mean_h(exp_a0) + 0.5) or (mean_h(t21_cell) >= mean_h(t21_a0) + 0.5)
    report["step1"] = step1_rows
    report["step1_beat_alpha0"] = bool(beat)
    if beat:
        report["verdict"] = "LEAP_CONFIRMED_SCALE_4FOLD"
    else:
        report["verdict"] = "FGW_KILL"
    report["wall"] = time.time() - t_all
    outp = OUT / "REPORT_exp116_qap.json"
    outp.write_text(json.dumps(clean(report), indent=2))
    print_tables(report)
    print(f"\nVERDICT = {report['verdict']}", flush=True)
    print(f"wall={report['wall']:.1f}s ALLOW_KAGGLE_SUBMIT=False", flush=True)
    print(f"wrote {outp}", flush=True)


def print_tables(report: dict) -> None:
    print("\n=== TABLE 1 gates ===", flush=True)
    g = report["gates"]
    print(
        f"  rotation_invariance_err={g['rotation_invariance_err']:.3e} diag_zero_assert={g['diag_zero_assert']} "
        f"row_perm_err={g['row_perm_err']:.3e}",
        flush=True,
    )
    print(
        f"  T2_1 parity m1={g['T2_1_parity']['mice1']:.3f} m2={g['T2_1_parity']['mice2']:.3f} "
        f"mean={g['T2_1_mean']:.3f}",
        flush=True,
    )
    if "B_shuf_NegCtrl_hS" in g:
        b = g["B_shuf_NegCtrl_hS"]
        print(f"  B_shuf_NegCtrl_hS m1={b['mice1']:.2f} m2={b['mice2']:.2f} mean={b['mean']:.2f}", flush=True)
    print("\n=== TABLE 2 Step0 RSA oracle ===", flush=True)
    print(
        f"{'task':10s} | {'A':12s} | {'B':16s} | {'m1 corr/T1/R20/R100/hS':28s} | "
        f"{'m2 corr/T1/R20/R100/hS':28s} | {'mean_hS':7s} | GATE",
        flush=True,
    )
    for rec in report["step0"]:
        def fmt(sc):
            return f"{sc['corr']:+.3f}/{sc['Top1_pct']:5.1f}/{sc['R20_pct']:5.1f}/{sc['R100_pct']:5.1f}/{sc['hybrid_S']:5.2f}"

        print(
            f"{rec['task']:10s} | {rec['A_mode']:12s} | {rec['B_mode']:16s} | "
            f"{fmt(rec['mice1']):28s} | {fmt(rec['mice2']):28s} | {rec['mean_hS']:7.2f} | {rec['STEP0_GATE']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
