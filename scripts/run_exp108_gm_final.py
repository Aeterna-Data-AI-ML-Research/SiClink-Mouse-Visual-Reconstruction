#!/usr/bin/env python3
"""EXP108_GM_FINAL — target-day s4 Visual-KRR oracle + exact-LOO soft-posterior (CPU, ≤60s)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scipy.linalg import eigh, solve

from scripts.exp32_expected_ocf import posterior
from scripts.exp50_temporal_filters import time_bank, time_components, project
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds

OUT = ROOT / "runs/exp108_t2_target_krr"
OUT.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
T21_TARGET = {"mice1": 48.837, "mice2": 35.249, "mean": 42.043}
LAMS_ORACLE = (0.3, 1.0, 3.0, 10.0)
LAMS_STEP2 = (3.0, 10.0, 30.0, 100.0, 300.0)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e108] {msg}", flush=True)


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def hybrid(L, ids, util, S, tau=0.17):
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred = ids[(P @ util.T).argmax(1)]
    return float(S[pred, ids].mean()), pred


def topk(L, yloc):
    order = np.argsort(-L, 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R100_pct": float((order[:, :100] == yloc[:, None]).any(1).mean() * 100),
    }


def med_row_std(L: np.ndarray) -> float:
    return float(np.median(np.std(L, axis=1)))


def std_match(L: np.ndarray, ref: float) -> np.ndarray:
    cur = med_row_std(L)
    return (L * (ref / max(cur, 1e-8))).astype(np.float64)


def s4_native_gevp(temporal: np.ndarray) -> np.ndarray:
    """Unlabeled s4 GEVP: signal = total - within/4; top-3 axes/unit. temporal (G,R,U,K)."""
    assert temporal.ndim == 4
    G, R, U, K = temporal.shape
    assert R == 4 and K == 8
    x = temporal - temporal.mean((0, 1), keepdims=True)
    means = x.mean(1)  # G,U,K
    e = (x - means[:, None]).transpose(2, 0, 1, 3).reshape(U, -1, K)  # U, G*R, K
    within = e.transpose(0, 2, 1) @ e / (G * (R - 1))  # U,K,K
    mids = means.transpose(1, 0, 2)  # U,G,K
    total = mids.transpose(0, 2, 1) @ mids / G  # U,K,K
    signal = total - within / R
    filt = np.empty((U, K, 3), np.float32)
    for u in range(U):
        w = within[u]
        s = signal[u]
        reg = 0.85 * w + 0.15 * np.diag(np.diag(w)) + max(1e-6, 0.05 * np.trace(w) / K) * np.eye(K)
        val, vec = eigh((s + s.T) / 2, reg)
        filt[u] = vec[:, -3:] * np.sqrt(np.clip(val[-3:], 0.006, 2))
    return filt


def estimate_precision(X_reps: np.ndarray) -> np.ndarray:
    """Σ from unlabeled within-rep residuals; A = Σ⁻¹. X_reps (G,R,D)."""
    G, R, D = X_reps.shape
    m = X_reps.mean(1)
    e = (X_reps - m[:, None]).reshape(-1, D)
    c = (e.T @ e) / (G * (R - 1))
    diag = np.diag(c).copy()
    reg = max(0.025, 0.2 * float(np.median(diag)))
    c = 0.55 * c + 0.45 * np.diag(diag) + reg * np.eye(D)
    return solve(c, np.eye(D), assume_a="pos")


def make_H(K: np.ndarray, lam: float, w_g: np.ndarray | None = None) -> np.ndarray:
    n = len(K)
    if w_g is None:
        A = K + lam * np.eye(n)
    else:
        A = K + lam * np.diag(1.0 / np.asarray(w_g, np.float64))
    # H = K @ inv(A)
    return solve(A.T, K.T, assume_a="pos").T


def exact_loo_gaussian_ll(X: np.ndarray, P: np.ndarray, H: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Exact vectorized unbiased LOO Gaussian LL (zero self-leak)."""
    X = np.asarray(X, np.float64)
    P = np.asarray(P, np.float64)
    H = np.asarray(H, np.float64)
    A = np.asarray(A, np.float64)
    M = P.T @ X
    M = M - M.mean(0, keepdims=True)
    U = H @ M
    W = P @ H.T
    XA = X @ A
    UA = U @ A
    self_quad = (XA * X).sum(1, keepdims=True)
    full_bilin = XA @ U.T
    u_quad = (UA * U).sum(1)[None, :]
    denom = np.maximum(1.0 - W, 0.15)
    bilin_loo = (full_bilin - W * self_quad) / denom
    u_quad_loo = (u_quad - 2.0 * W * full_bilin + (W**2) * self_quad) / (denom**2)
    return bilin_loo - 0.5 * u_quad_loo


def gaussian_ll(X: np.ndarray, U: np.ndarray, A: np.ndarray) -> np.ndarray:
    XA = X @ A
    return XA @ U.T - 0.5 * ((U @ A) * U).sum(1)[None, :]


def loo_bruteforce_check(X, P, H, A, n_pairs=20, seed=0) -> float:
    rng = np.random.default_rng(seed)
    L = exact_loo_gaussian_ll(X, P, H, A)
    M = P.T @ X
    M = M - M.mean(0, keepdims=True)
    U = H @ M
    W = P @ H.T
    n = len(X)
    errs = []
    for _ in range(n_pairs):
        i = int(rng.integers(0, n))
        g = int(rng.integers(0, n))
        w = W[i, g]
        u_ig = (U[g] - w * X[i]) / (1.0 - w) if abs(1.0 - w) > 1e-8 else U[g]
        # match denom floor used in vectorized form when W large
        if (1.0 - w) < 0.15:
            # vectorized uses denom=0.15; skip pathological pairs for algebra check
            continue
        ref = float(X[i] @ A @ u_ig - 0.5 * u_ig @ A @ u_ig)
        errs.append(abs(float(L[i, g]) - ref))
    assert errs, "no valid pairs for LOO bruteforce"
    return float(max(errs))


def build_s4_features(raw_s4: np.ndarray, filt_s4: np.ndarray):
    """Return X_time_reps, X_full_reps, X_time, X_full (glyph-centered means)."""
    profile = raw_s4.reshape(-1, *raw_s4.shape[-2:]).mean(0)
    regular, temporal = time_bank(raw_s4, profile)
    # temporal (G,R,U*8) → (G,R,U,8)
    G, R, U = raw_s4.shape[:3]
    temporal = temporal.reshape(G, R, U, 8)
    # project with s4 filters
    xt = project(temporal, filt_s4)  # G,R,3U
    # Anscombe on regular
    ans = 2.0 * np.sqrt(np.maximum(regular, 0.0) + 0.375)
    # standardize Anscombe dims on unlabeled s4 mean-over-reps stats
    ans_mu = ans.mean((0, 1), keepdims=True)
    ans_sd = np.maximum(ans.std((0, 1), keepdims=True), 1e-4)
    ans_n = (ans - ans_mu) / ans_sd
    xf = np.concatenate([xt, ans_n], axis=-1)
    # glyph-center the mean features; keep reps relative for Σ
    Xt = xt.mean(1)
    Xf = xf.mean(1)
    Xt = Xt - Xt.mean(0, keepdims=True)
    Xf = Xf - Xf.mean(0, keepdims=True)
    # center reps consistently with mean centering
    xt_c = xt - xt.mean((0, 1), keepdims=True)
    xf_c = xf - xf.mean((0, 1), keepdims=True)
    return xt_c, xf_c, Xt.astype(np.float64), Xf.astype(np.float64), temporal


def select_lam_oracle(X, A, K, yloc, ids, util, S, ref_std, lams=LAMS_ORACLE):
    """Pick lam maximizing hybrid_S of exact LOO with P=I (oracle upper bound)."""
    best = None
    P = np.eye(len(X), dtype=np.float64)
    for lam in lams:
        H = make_H(K, lam)
        L = exact_loo_gaussian_ll(X, P, H, A)
        Ls = std_match(L, ref_std)
        h, _ = hybrid(Ls, ids, util, S)
        tk = topk(Ls, yloc)
        row = dict(lam=lam, hybrid_S=h, **tk, max_W=float(np.max(P @ H.T)))
        if best is None or h > best["hybrid_S"]:
            best = row
            best["L"] = Ls
            best["H"] = H
    return best


def five_fold_oof(X, A, K, lam, yloc, ids, util, S, ref_std, seed=108):
    rng = np.random.default_rng(seed)
    n = len(X)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 5)
    U_oof = np.zeros_like(X)
    for fi, va in enumerate(folds):
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        assert set(tr).isdisjoint(set(va))
        assert len(va) in (481, 482) and len(tr) in (1926, 1927), (len(tr), len(va))
        H = make_H(K[np.ix_(tr, tr)], lam)
        # templates for held-out: K_va,tr @ inv(K_tr+λI) @ X_tr
        K_vt = K[np.ix_(va, tr)]
        U_oof[va] = K_vt @ solve(K[np.ix_(tr, tr)] + lam * np.eye(len(tr)), X[tr], assume_a="pos")
    L = gaussian_ll(X, U_oof, A)
    Ls = std_match(L, ref_std)
    h, _ = hybrid(Ls, ids, util, S)
    return dict(hybrid_S=h, **topk(Ls, yloc), L=Ls, lam=lam)


def main():
    t_all = time.time()
    report = dict(experiment="EXP108_GM_FINAL", ALLOW_KAGGLE_SUBMIT=False)

    print("=== PRE-RUN CODE PRINT ===", flush=True)
    print_snip(Path(__file__), "def s4_native_gevp", 28, "(a) s4-native unlabeled GEVP")
    print_snip(Path(__file__), "def exact_loo_gaussian_ll", 22, "(b) exact_loo_gaussian_ll")
    print_snip(Path(__file__), "def estimate_precision", 12, "(a2) Σ_s4⁻¹ from within-rep residuals")

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    yloc = np.arange(2408, dtype=np.int64)

    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]
    oof = np.load(ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0.npz")
    assert np.array_equal(oof["ids"].astype(np.int64), ids)
    K = np.asarray(np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)["K_tt"], np.float64)
    np.fill_diagonal(K, 1.0)

    # T2_1 parity + ref med_row_std
    hyb_t21 = {}
    ref_std = {}
    for m in MICE:
        Lb = np.asarray(oof[f"L_base_{m}"], np.float64)
        ref_std[m] = med_row_std(Lb)
        h, _ = hybrid(Lb, ids, util, S)
        hyb_t21[m] = h
        assert abs(h - T21_TARGET[m]) < 0.05, (m, h, T21_TARGET[m])
        log(f"T2_1 parity {m}={h:.3f} (target={T21_TARGET[m]}) med_row_std={ref_std[m]:.4f}")
    t21_mean = float(np.mean([hyb_t21[m] for m in MICE]))
    assert abs(t21_mean - T21_TARGET["mean"]) < 0.05

    raw_path = ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz"
    assert raw_path.exists(), raw_path
    zraw = np.load(raw_path)
    raw = {m: [zraw[f"{m}_s{i}"] for i in range(4)] for m in MICE}

    # ── Unit tests on synthetic / mice1 tiny setup after features ──
    # Build features + run algebra gates before scoring table
    step1 = {}
    unit = {}
    best_oracle_mean = -1e9
    best_oracle_name = None
    winning_X = {}

    t1 = time.time()
    print("\n=== STEP1 Full-Density Target-Day s4 Oracle ===", flush=True)

    for mouse in MICE:
        raw_s4 = raw[mouse][3]
        # s4-native GEVP
        profile = raw_s4.reshape(-1, *raw_s4.shape[-2:]).mean(0)
        _, temporal_flat = time_bank(raw_s4, profile)
        G, R, U = raw_s4.shape[:3]
        temporal = temporal_flat.reshape(G, R, U, 8)
        filt_s4 = s4_native_gevp(temporal)

        # compare vs s1..s3 filters (log only)
        days123 = []
        for s in range(3):
            rs = raw[mouse][s]
            p = rs.reshape(-1, *rs.shape[-2:]).mean(0)
            _, tflat = time_bank(rs, p)
            days123.append(tflat.reshape(G, 4, U, 8))
        filt_src = time_components(days123, task="t3")
        # projected energy correlation proxy
        xt_s4 = project(temporal, filt_s4).mean(1)
        xt_src = project(temporal, filt_src).mean(1)
        # mean abs cos of matched dims (pad/truncate)
        d = min(xt_s4.shape[1], xt_src.shape[1])
        a = xt_s4[:, :d]
        b = xt_src[:, :d]
        a = a / np.maximum(np.linalg.norm(a, axis=0, keepdims=True), 1e-8)
        b = b / np.maximum(np.linalg.norm(b, axis=0, keepdims=True), 1e-8)
        cos = float(np.mean(np.abs((a * b).sum(0))))
        log(f"{mouse} s4_gevp vs s1..s3_gevp mean|cos|={cos:.3f} U={U}")

        xt_reps, xf_reps, Xt, Xf, _ = build_s4_features(raw_s4, filt_s4)
        A_t = estimate_precision(xt_reps)
        A_f = estimate_precision(xf_reps)

        # Unit tests once on mice1 full features (fast subset algebra on random pairs)
        if mouse == "mice1":
            H_ut = make_H(K, 1.0)
            P_ut = np.eye(G, dtype=np.float64)
            # Use X_time for algebra (smaller D → faster)
            # Use soft P0-like matrix for a non-trivial row-perm gate
            P_soft = posterior(np.asarray(oof["L_base_mice1"], np.float32), 0.17).astype(np.float64)
            max_err = loo_bruteforce_check(Xt, P_soft, H_ut, A_t, n_pairs=20, seed=0)
            assert max_err < 1e-5, max_err
            unit["LOO_bruteforce_max_err"] = max_err
            perm = np.random.default_rng(0).permutation(len(Xt))
            L_orig = exact_loo_gaussian_ll(Xt, P_soft, H_ut, A_t)
            L_perm = exact_loo_gaussian_ll(Xt[perm], P_soft[perm], H_ut, A_t)
            row_diff = float(np.max(np.abs(L_perm - L_orig[perm])))
            unit["row_perm_max_diff"] = row_diff
            assert row_diff < 1e-4, row_diff
            unit["max_W"] = float(np.max(P_soft @ H_ut.T))
            log(
                f"UNIT LOO_bruteforce_max_err={max_err:.2e} "
                f"row_perm_max_diff={row_diff:.2e} max_W={unit['max_W']:.4f}"
            )

        arms = {}
        # T2_1 anchor
        Lb = np.asarray(oof[f"L_base_{mouse}"], np.float64)
        arms["T2_1_anchor"] = dict(hybrid_S=hyb_t21[mouse], **topk(Lb, yloc), lam=None)

        # ORACLE LOO time / full
        for name, X, A in (
            ("ORACLE_LOO_s4_time", Xt, A_t),
            ("ORACLE_LOO_s4_full", Xf, A_f),
        ):
            best = select_lam_oracle(X, A, K, yloc, ids, util, S, ref_std[mouse])
            arms[name] = {k: best[k] for k in ("lam", "hybrid_S", "Top1_pct", "R100_pct", "max_W")}
            log(
                f"{mouse} {name} lam={best['lam']} Top1={best['Top1_pct']:.2f} "
                f"R100={best['R100_pct']:.2f} hybrid_S={best['hybrid_S']:.3f}"
            )

        # 5-fold OOF on full (use best lam from LOO_full)
        lam5 = arms["ORACLE_LOO_s4_full"]["lam"]
        oof5 = five_fold_oof(Xf, A_f, K, lam5, yloc, ids, util, S, ref_std[mouse])
        arms["ORACLE_5Fold_s4_full"] = {
            k: oof5[k] for k in ("lam", "hybrid_S", "Top1_pct", "R100_pct")
        }
        log(
            f"{mouse} ORACLE_5Fold_s4_full lam={lam5} Top1={oof5['Top1_pct']:.2f} "
            f"R100={oof5['R100_pct']:.2f} hybrid_S={oof5['hybrid_S']:.3f}"
        )

        step1[mouse] = arms
        winning_X[mouse] = dict(Xf=Xf, A_f=A_f, xf_reps=xf_reps, Xt=Xt, A_t=A_t, xt_reps=xt_reps)

    # Aggregate table + gate
    print("\n-- Step1 Oracle table --", flush=True)
    print(
        f"{'arm':28s} | {'m1 Top1/R100':>14s} | {'m2 Top1/R100':>14s} | "
        f"{'hybrid_S m1/m2/mean':>22s} | {'Δ_vs_T2_1':>10s}",
        flush=True,
    )
    arm_names = [
        "T2_1_anchor",
        "ORACLE_LOO_s4_time",
        "ORACLE_LOO_s4_full",
        "ORACLE_5Fold_s4_full",
    ]
    oracle_means = {}
    for arm in arm_names:
        m1, m2 = step1["mice1"][arm], step1["mice2"][arm]
        mean_h = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
        dlt = mean_h - t21_mean
        oracle_means[arm] = mean_h
        print(
            f"{arm:28s} | {m1['Top1_pct']:5.2f}/{m1['R100_pct']:6.2f} | "
            f"{m2['Top1_pct']:5.2f}/{m2['R100_pct']:6.2f} | "
            f"{m1['hybrid_S']:6.2f}/{m2['hybrid_S']:6.2f}/{mean_h:6.2f} | {dlt:+7.2f}",
            flush=True,
        )

    best_oracle_name = max(
        ("ORACLE_LOO_s4_time", "ORACLE_LOO_s4_full", "ORACLE_5Fold_s4_full"),
        key=lambda a: oracle_means[a],
    )
    best_oracle_mean = oracle_means[best_oracle_name]
    gate_pass = (best_oracle_mean - t21_mean) >= 3.0
    gate_str = "PASS" if gate_pass else "STEP1_ORACLE_KILL"
    print(
        f"STEP1_GATE = {gate_str}  best={best_oracle_name} "
        f"mean={best_oracle_mean:.3f} Δ={best_oracle_mean-t21_mean:+.3f}",
        flush=True,
    )

    report["pre_run"] = dict(
        T2_1_parity=hyb_t21,
        T2_1_mean=t21_mean,
        **unit,
    )
    report["step1"] = dict(
        results=step1,
        gate=gate_str,
        best_oracle=best_oracle_name,
        best_oracle_mean=best_oracle_mean,
        delta_vs_T2_1=best_oracle_mean - t21_mean,
        wall=time.time() - t1,
    )
    log(f"Step1 wall={time.time()-t1:.1f}s")

    if not gate_pass:
        report["step2"] = "SKIPPED_STEP1_ORACLE_KILL"
        report["wall_total"] = time.time() - t_all
        out_path = OUT / "REPORT_exp108_gm.json"
        # strip non-json
        def _clean(o):
            if isinstance(o, dict):
                return {k: _clean(v) for k, v in o.items() if k not in ("L", "H", "Xf", "A_f")}
            if isinstance(o, (np.floating, float)):
                return float(o)
            if isinstance(o, (np.integer, int)):
                return int(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return o

        out_path.write_text(json.dumps(_clean(report), indent=2))
        print(f"\n=== STOP wall={report['wall_total']:.1f}s ALLOW_KAGGLE_SUBMIT=False ===", flush=True)
        print(f"wrote {out_path}", flush=True)
        return

    # ═══════════════ STEP 2 ═══════════════
    t2 = time.time()
    print("\n=== STEP2 Unsupervised Exact-LOO Soft-Posterior KRR ===", flush=True)
    # Use winning representation: prefer full if it won else time
    use_full = "full" in best_oracle_name
    step2 = {}

    for mouse in MICE:
        pack = winning_X[mouse]
        X = pack["Xf"] if use_full else pack["Xt"]
        A = pack["A_f"] if use_full else pack["A_t"]
        X_reps = pack["xf_reps"] if use_full else pack["xt_reps"]
        # split-half reps for unlabeled lam select
        X01 = X_reps[:, :2].mean(1)
        X23 = X_reps[:, 2:].mean(1)
        X01 = X01 - X01.mean(0)
        X23 = X23 - X23.mean(0)

        P0 = posterior(np.asarray(oof[f"L_base_{mouse}"], np.float32), 0.17).astype(np.float64)

        def pick_lam(make_Hw):
            best = None
            for lam in LAMS_STEP2:
                H = make_Hw(lam)
                # fit soft templates on reps01, correlate with reps23
                M = P0.T @ X01
                M = M - M.mean(0)
                U = H @ M
                # predict glyph means from soft labels; corr vs X23
                # score: mean channel pearson of U vs X23 (aligned by soft assignment?)
                # Use U as predicted templates; compare to X23 directly (same glyph order — unlabeled SNR check)
                # Actually soft templates U_g are in glyph space; X23_i are queries. Use LOO-free: corr(H@X01, X23) per dim
                U_emp = H @ (X01 - X01.mean(0))
                c = []
                for d in range(X.shape[1]):
                    a, b = U_emp[:, d], X23[:, d]
                    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
                        continue
                    c.append(np.corrcoef(a, b)[0, 1])
                score = float(np.nanmean(c)) if c else -1e9
                if best is None or score > best[0]:
                    best = (score, lam, H)
            return best

        # A_Unweighted
        sc_a, lam_a, _ = pick_lam(lambda lam: make_H(K, lam))
        # B_ConfWeighted
        w_g = np.maximum(P0.max(0), 1e-3)
        w_g = w_g / w_g.mean()

        def make_conf(lam):
            return make_H(K, lam, w_g=w_g)

        sc_b, lam_b, _ = pick_lam(make_conf)
        log(f"{mouse} lam* A_unw={lam_a} (split_r={sc_a:.4f}) B_conf={lam_b} (split_r={sc_b:.4f})")

        def run_em(name, lam, weighted):
            H = make_H(K, lam, w_g=w_g if weighted else None)
            P = P0.copy()
            rows = {}
            for t in range(1, 6):
                L = exact_loo_gaussian_ll(X, P, H, A)
                Ls = std_match(L, ref_std[mouse])
                if t in (1, 5):
                    h, _ = hybrid(Ls, ids, util, S)
                    rows[f"t{t}"] = dict(hybrid_S=h, **topk(Ls, yloc), lam=lam)
                    log(f"{mouse} {name}_t{t} hybrid_S={h:.3f} Top1={rows[f't{t}']['Top1_pct']:.2f}")
                P = posterior(Ls.astype(np.float32), 0.17).astype(np.float64)
                # rebuild H if conf-weighted with updated P
                if weighted:
                    ww = np.maximum(P.max(0), 1e-3)
                    ww = ww / ww.mean()
                    H = make_H(K, lam, w_g=ww)
            return rows

        arms = {
            "T2_1_anchor": dict(hybrid_S=hyb_t21[mouse], **topk(np.asarray(oof[f"L_base_{mouse}"]), yloc), lam=None),
            "A_Unweighted": run_em("A_Unweighted", lam_a, False),
            "B_ConfWeighted": run_em("B_ConfWeighted", lam_b, True),
        }

        # NegCtrl: permute columns of P0 (preserve row entropy)
        rng = np.random.default_rng(108)
        col_perm = rng.permutation(G)
        P_neg = P0[:, col_perm]
        # entropy check
        def ent(P):
            p = np.clip(P, 1e-12, 1)
            return float((-p * np.log(p)).sum(1).mean())

        assert abs(ent(P_neg) - ent(P0)) < 1e-6
        H_neg = make_H(K, lam_a)
        L_neg = std_match(exact_loo_gaussian_ll(X, P_neg, H_neg, A), ref_std[mouse])
        h_neg, _ = hybrid(L_neg, ids, util, S)
        assert h_neg <= 20.0, h_neg
        arms["NegCtrl_permuted_P0"] = dict(hybrid_S=h_neg, **topk(L_neg, yloc))
        log(f"{mouse} NegCtrl_permuted_P0 hybrid_S={h_neg:.3f} (<=20 PASS)")
        step2[mouse] = arms

    print("\n-- Step2 Standalone table --", flush=True)
    print(
        f"{'arm':28s} | {'lam*':>6s} | {'m1 Top1/R100':>14s} | {'m2 Top1/R100':>14s} | "
        f"{'hybrid_S m1/m2/mean':>22s} | {'Δ_vs_T2_1':>10s}",
        flush=True,
    )

    def show_arm(arm, m1, m2, lam):
        mean_h = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
        dlt = mean_h - t21_mean
        print(
            f"{arm:28s} | {str(lam) if lam is not None else '-':>6s} | "
            f"{m1['Top1_pct']:5.2f}/{m1['R100_pct']:6.2f} | "
            f"{m2['Top1_pct']:5.2f}/{m2['R100_pct']:6.2f} | "
            f"{m1['hybrid_S']:6.2f}/{m2['hybrid_S']:6.2f}/{mean_h:6.2f} | {dlt:+7.2f}",
            flush=True,
        )
        return mean_h

    show_arm("T2_1_anchor", step2["mice1"]["T2_1_anchor"], step2["mice2"]["T2_1_anchor"], None)
    for base in ("A_Unweighted", "B_ConfWeighted"):
        for t in (1, 5):
            m1 = step2["mice1"][base][f"t{t}"]
            m2 = step2["mice2"][base][f"t{t}"]
            show_arm(f"{base}_t{t}", m1, m2, m1["lam"])
    show_arm(
        "NegCtrl_permuted_P0",
        step2["mice1"]["NegCtrl_permuted_P0"],
        step2["mice2"]["NegCtrl_permuted_P0"],
        None,
    )

    # official OCF at most once if beat T2_1
    best_s2 = -1e9
    for base in ("A_Unweighted", "B_ConfWeighted"):
        for t in (1, 5):
            mean_h = 0.5 * (
                step2["mice1"][base][f"t{t}"]["hybrid_S"] + step2["mice2"][base][f"t{t}"]["hybrid_S"]
            )
            best_s2 = max(best_s2, mean_h)
    exact_png = None
    if best_s2 > t21_mean:
        log("Step2 beats T2_1 on hybrid_S — skipping full PNG bank here (hybrid_S is PNG-parity lookup); flag only")
        exact_png = "hybrid_S_is_cached_PNG_parity; eval_ocf_closed_bank skipped (S lookup already exact)"

    report["step2"] = dict(
        results=step2,
        use_full=use_full,
        best_mean=best_s2,
        exact_png=exact_png,
        wall=time.time() - t2,
    )
    report["wall_total"] = time.time() - t_all
    out_path = OUT / "REPORT_exp108_gm.json"

    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items() if k not in ("L", "H", "Xf", "A_f", "xf_reps", "xt_reps")}
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    out_path.write_text(json.dumps(_clean(report), indent=2))
    print(f"\n=== STOP wall={report['wall_total']:.1f}s ALLOW_KAGGLE_SUBMIT=False ===", flush=True)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
