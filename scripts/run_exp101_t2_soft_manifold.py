#!/usr/bin/env python3
"""EXP101_V2_T2_ORACLE_AND_ALIGN — 50/50 ORACLE_3 gate + soft-align (Fold-0 T2, CPU)."""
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
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from scripts.exp32_expected_ocf import posterior
from siclink.exp101_t2_align.align import (
    align_and_score,
    align_step,
    anscombe_4win,
    cosine_logits,
    row_norm,
    soft_align_score,
    weighted_ridge,
    zscore_cols,
)
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds

OUT = ROOT / "runs/exp101_t2_align"
CACHE = ROOT / ".cache_tmp/exp101_t2_align"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

MICE = ("mice1", "mice2")
T2_1_ANCHOR = 38.982
LAM_ORACLE = (10, 30, 100, 300, 1000, 3000)
LAM_UNSUP = (30, 100, 300, 1000, 3000, 10000)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e101v2] {msg}", flush=True)


def med_row_std(L: np.ndarray) -> float:
    return float(np.median(np.asarray(L, np.float64).std(1)))


def scale_match_med(L: np.ndarray, ref_med: float) -> np.ndarray:
    L = np.asarray(L, np.float64)
    cur = np.median(L.std(1)) + 1e-8
    return (L * (ref_med / cur)).astype(np.float32)


def top1_r100(L: np.ndarray, truth: np.ndarray | None = None) -> tuple[float, float]:
    G = len(L)
    truth = np.arange(G) if truth is None else np.asarray(truth)
    order = np.argsort(-np.asarray(L), 1)
    # map local truth positions: if truth are local indices into this L block
    top1 = float((order[:, 0] == truth).mean())
    r100 = float((order[:, :100] == truth[:, None]).any(1).mean())
    return top1, r100


def hybrid_ocf(L: np.ndarray, ids: np.ndarray, util: np.ndarray, S: np.ndarray, tau: float = 0.17) -> float:
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred = ids[(P @ util.T).argmax(1)]
    return float(S[pred, ids].mean())


def metrics_full(L, ids, util, S, tau=0.17):
    t1, r = top1_r100(L)
    return dict(top1=t1, r_at_100=r, hybrid_S_OCF=hybrid_ocf(L, ids, util, S, tau), med_row_std=med_row_std(L))


def metrics_val1204(L_full, ids, util, S, val_idx, tau=0.17):
    """Val queries only: Top1/R100 vs full gallery; hybrid via full-square posterior then val rows."""
    Lv = L_full[val_idx]
    order = np.argsort(-Lv, 1)
    t1 = float((order[:, 0] == val_idx).mean())
    r100 = float((order[:, :100] == val_idx[:, None]).any(1).mean())
    P = posterior(np.asarray(L_full, np.float32), float(tau))
    pred_local = (P @ util.T).argmax(1)
    pred = ids[pred_local[val_idx]]
    gt = ids[val_idx]
    hyb = float(S[pred, gt].mean())
    return dict(top1=t1, r_at_100=r100, hybrid_S_OCF=hyb, med_row_std=med_row_std(Lv))


def read_rec(root, entry):
    from siclink.exp28_krr_assign.baseline import load_block

    d = load_block(root / entry["path"], entry["n_units"], windows=[(i, i + 1) for i in range(25)])
    bins = d["X"].reshape(-1, entry["n_units"], 25)
    order = np.lexsort((d["ids"].astype(str), d["y"]))
    return bins[order].reshape(2748, 4, entry["n_units"], 25)


def session_feat(raw, reps=None):
    x = raw if reps is None else raw[:, reps]
    w = anscombe_4win(x)  # G,R,U,4
    return w.mean(1).reshape(w.shape[0], -1).astype(np.float32)


def build_Z_src(raws_train):
    """Mean of per-session z-scored templates from s1..s3 ONLY."""
    assert len(raws_train) == 3
    zs = [zscore_cols(session_feat(r)) for r in raws_train]
    return zscore_cols(np.mean(np.stack(zs, 0), 0))


def pca64(Z_src):
    X = np.asarray(Z_src, np.float64)
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(64, Vt.shape[0])
    return zscore_cols((Xc @ Vt[:k].T).astype(np.float32))


def ridge_cv_lambda(X, Y, fit_idx, lams=LAM_ORACLE, seed=101):
    """5-fold CV inside fit_idx → best λ by MSE."""
    rng_idx = np.asarray(fit_idx)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    best_lam, best = lams[0], 1e99
    for lam in lams:
        mses = []
        for tr, va in kf.split(rng_idx):
            f_tr, f_va = rng_idx[tr], rng_idx[va]
            clf = Ridge(alpha=float(lam), fit_intercept=True)
            clf.fit(X[f_tr], Y[f_tr])
            pred = clf.predict(X[f_va])
            mses.append(float(np.mean((pred - Y[f_va]) ** 2)))
        m = float(np.mean(mses))
        if m < best:
            best, best_lam = m, float(lam)
    return best_lam


def pick_lambda_unlabeled(Xa, Y, w, Xb, lams=LAM_UNSUP):
    """Fit W on reps01 soft targets → max mean cos(Xb@W, Y) — zero labels."""
    best_lam, best = lams[0], -1e9
    for lam in lams:
        W = weighted_ridge(Xa, Y, w, lam)
        Qb = row_norm(Xb @ W)
        Yn = row_norm(Y)
        score = float((Qb * Yn).sum(1).mean())
        if score > best:
            best, best_lam = score, float(lam)
    return best_lam


def print_prerun():
    src = (ROOT / "siclink/exp101_t2_align/align.py").read_text().splitlines()
    print("=== MANDATORY PRE-RUN CODE PRINT ===", flush=True)
    # (b) align_step
    i = next(j for j, l in enumerate(src) if l.startswith("def align_step"))
    print("--- (b) align_step / soft-target solver ---", flush=True)
    for k, l in enumerate(src[i : i + 20], i + 1):
        print(f"{k:4d}| {l}", flush=True)
    i = next(j for j, l in enumerate(src) if l.startswith("def align_and_score"))
    print("--- (b) align_and_score ---", flush=True)
    for k, l in enumerate(src[i : i + 8], i + 1):
        print(f"{k:4d}| {l}", flush=True)
    # (c) posterior from exp32
    p = (ROOT / "scripts/exp32_expected_ocf.py").read_text().splitlines()
    i = next(j for j, l in enumerate(p) if l.startswith("def posterior"))
    print("--- (c) posterior decoder ---", flush=True)
    for k, l in enumerate(p[i : i + 15], i + 1):
        print(f"{k:4d}| {l}", flush=True)
    print("--- (a) 50/50 oracle split (inline) ---", flush=True)
    print("  fit_idx, val_idx = rng.permutation(2408)[:1204], complement; assert disjoint", flush=True)
    print("=== END PRE-RUN PRINT ===", flush=True)


def main():
    t0 = time.time()
    print_prerun()

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    held_name = ids_f.heldout_session
    train_names = list(ids_f.train_sessions)
    assert held_name == "session4" and train_names == ["session1", "session2", "session3"]
    train_sessions = [0, 1, 2]
    heldout_session = 3
    assert heldout_session == 3 and 3 not in train_sessions

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]
    oof = np.load(ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0.npz")
    assert np.array_equal(oof["ids"].astype(np.int64), ids)

    log("loading Fold-0 raw…")
    name_to_idx = {f"session{i+1}": i for i in range(4)}
    data = {}
    for mouse in MICE:
        sess = {}
        for sname, si in name_to_idx.items():
            e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == sname)
            sess[si] = read_rec(root, e)[ids]
        data[mouse] = sess

    # fixed 50/50 split (same across mice for fair table)
    rng = np.random.default_rng(10101)
    perm_g = rng.permutation(2408)
    fit_idx = np.sort(perm_g[:1204])
    val_idx = np.sort(perm_g[1204:])
    assert set(fit_idx).isdisjoint(set(val_idx))
    assert len(fit_idx) == 1204 and len(val_idx) == 1204
    log(f"50/50 split OK |fit|={len(fit_idx)} |val|={len(val_idx)}")

    step1 = {}
    feats = {}
    for mouse in MICE:
        raws_tr = [data[mouse][i] for i in train_sessions]
        Z_src = build_Z_src(raws_tr)
        Z_pca = pca64(Z_src)
        X_s4 = zscore_cols(session_feat(data[mouse][heldout_session]))
        Xa = zscore_cols(session_feat(data[mouse][heldout_session], reps=[0, 1]))
        Xb = zscore_cols(session_feat(data[mouse][heldout_session], reps=[2, 3]))
        L_t21 = oof[f"L_base_{mouse}"].astype(np.float32)
        ref_med = med_row_std(L_t21)
        m_full = metrics_full(L_t21, ids, util, S)
        m_val = metrics_val1204(L_t21, ids, util, S, val_idx)
        log(
            f"{mouse} T2_1 full hyb={m_full['hybrid_S_OCF']:.3f} med_std={m_full['med_row_std']:.3f} | "
            f"val1204 hyb={m_val['hybrid_S_OCF']:.3f} top1={100*m_val['top1']:.2f}%"
        )

        # ORACLE_3 raw Z_src
        lam_src = ridge_cv_lambda(X_s4, Z_src, fit_idx, LAM_ORACLE, seed=101 + (0 if mouse == "mice1" else 1))
        clf = Ridge(alpha=lam_src, fit_intercept=True)
        clf.fit(X_s4[fit_idx], Z_src[fit_idx])
        L_src = cosine_logits(clf.predict(X_s4), Z_src)
        L_src_sm = scale_match_med(L_src, ref_med)
        m_src = metrics_val1204(L_src_sm, ids, util, S, val_idx)
        # also raw argmax stats on val (no posterior)
        order = np.argsort(-L_src[val_idx], 1)
        raw_t1 = float((order[:, 0] == val_idx).mean())
        raw_r = float((order[:, :100] == val_idx[:, None]).any(1).mean())

        # ORACLE_3 PCA64
        lam_pca = ridge_cv_lambda(X_s4, Z_pca, fit_idx, LAM_ORACLE, seed=201 + (0 if mouse == "mice1" else 1))
        clf2 = Ridge(alpha=lam_pca, fit_intercept=True)
        clf2.fit(X_s4[fit_idx], Z_pca[fit_idx])
        L_pca = cosine_logits(clf2.predict(X_s4), Z_pca)
        L_pca_sm = scale_match_med(L_pca, ref_med)
        m_pca = metrics_val1204(L_pca_sm, ids, util, S, val_idx)

        step1[mouse] = dict(
            T2_1_full=m_full,
            T2_1_val1204=m_val,
            ORACLE_3_50_50_raw={**m_src, "lam": lam_src, "raw_top1": raw_t1, "raw_r100": raw_r},
            ORACLE_3_50_50_pca64={**m_pca, "lam": lam_pca},
        )
        feats[mouse] = dict(
            Z_src=Z_src,
            Z_pca=Z_pca,
            X_s4=X_s4,
            Xa=Xa,
            Xb=Xb,
            L_t21=L_t21,
            ref_med=ref_med,
        )
        log(
            f"  {mouse} ORACLE raw λ={lam_src} val_hyb={m_src['hybrid_S_OCF']:.3f} "
            f"top1={100*m_src['top1']:.2f}% | pca64 λ={lam_pca} val_hyb={m_pca['hybrid_S_OCF']:.3f}"
        )

    def mean_hyb(arm_key):
        return 0.5 * (step1["mice1"][arm_key]["hybrid_S_OCF"] + step1["mice2"][arm_key]["hybrid_S_OCF"])

    t21_val = mean_hyb("T2_1_val1204")
    ora_raw = mean_hyb("ORACLE_3_50_50_raw")
    ora_pca = mean_hyb("ORACLE_3_50_50_pca64")
    ora_best = max(ora_raw, ora_pca)
    delta_gate = ora_best - t21_val
    step1_pass = delta_gate >= 3.0

    print("\n=== STEP1 50/50 Held-Out ORACLE_3 Gate (val1204, STANDALONE) ===")
    print(
        f"{'arm':28s} | {'m1_Top1%':>8} | {'m1_R100%':>8} | {'m2_Top1%':>8} | {'m2_R100%':>8} | "
        f"{'hyb_m1':>7} | {'hyb_m2':>7} | {'hyb_mean':>8} | {'Δ_vs_T2_1_val':>12}"
    )
    for name, key in (
        ("T2_1_on_val1204", "T2_1_val1204"),
        ("ORACLE_3_50_50_raw", "ORACLE_3_50_50_raw"),
        ("ORACLE_3_50_50_pca64", "ORACLE_3_50_50_pca64"),
    ):
        m1, m2 = step1["mice1"][key], step1["mice2"][key]
        mean = 0.5 * (m1["hybrid_S_OCF"] + m2["hybrid_S_OCF"])
        dlt = mean - t21_val
        print(
            f"{name:28s} | {100*m1['top1']:8.2f} | {100*m1['r_at_100']:8.2f} | "
            f"{100*m2['top1']:8.2f} | {100*m2['r_at_100']:8.2f} | "
            f"{m1['hybrid_S_OCF']:7.3f} | {m2['hybrid_S_OCF']:7.3f} | {mean:8.3f} | {dlt:+12.3f}"
        )
    gate_str = "PASS" if step1_pass else "ORACLE_DISPROVED"
    print(f"STEP1_GATE = {gate_str}  (best_ORACLE={ora_best:.3f} vs T2_1_val={t21_val:.3f} Δ={delta_gate:+.3f})")

    report = dict(
        experiment="EXP101_V2_T2_ORACLE_AND_ALIGN",
        ALLOW_KAGGLE_SUBMIT=False,
        fold=0,
        heldout_session=heldout_session,
        train_sessions=train_sessions,
        step1=step1,
        step1_gate=gate_str,
        step1_delta=delta_gate,
        t21_val_mean=t21_val,
        ora_best=ora_best,
    )

    if not step1_pass:
        report["verdict"] = "ORACLE_DISPROVED"
        report["elapsed_sec"] = time.time() - t0
        (OUT / "REPORT_exp101_v2.json").write_text(json.dumps(report, indent=2, default=float))
        print(f"\nVERDICT=ORACLE_DISPROVED — skip Step 2")
        print("ALLOW_KAGGLE_SUBMIT=False STOP")
        log(f"wrote {OUT/'REPORT_exp101_v2.json'} in {time.time()-t0:.1f}s")
        return

    # ── Step 2 ──
    log("STEP1 PASS — running unsupervised soft-align…")
    # Permutation gate on mice1
    f0 = feats["mice1"]
    P0 = posterior(f0["L_t21"], 0.17)
    L_orig = align_and_score(f0["X_s4"], P0, f0["Z_src"], lam=100.0, p_conf=0.5)
    perm = np.random.default_rng(0).permutation(len(f0["X_s4"]))
    L_perm = align_and_score(f0["X_s4"][perm], P0[perm], f0["Z_src"], lam=100.0, p_conf=0.5)
    max_delta = float(np.max(np.abs(L_perm - L_orig[perm])))
    assert max_delta <= 1e-4, f"PERM_FAIL {max_delta}"
    log(f"row_perm_max_diff={max_delta:.3e}")

    step2 = {}
    L_store = {}
    for mouse in MICE:
        f = feats[mouse]
        P = posterior(f["L_t21"], 0.17)
        best_arm = None
        tracks = {}
        for zname, Z in (("Z_src", f["Z_src"]), ("Z_pca64", f["Z_pca"])):
            for p_conf in (0.0, 0.5, 1.0):
                P_t = P.copy()
                L_hist = []
                for t in range(1, 6):
                    w = np.power(np.maximum(P_t.max(1), 0.0), p_conf)
                    w = w / (w.mean() + 1e-12)
                    Y = P_t @ Z
                    lam = pick_lambda_unlabeled(f["Xa"], Y, w, f["Xb"])
                    L_al, W, _ = align_step(f["X_s4"], Z, P_t, lam=lam, p_conf=p_conf, X_fit=f["Xa"])
                    L_sm = scale_match_med(L_al, f["ref_med"])
                    L_hist.append(L_sm)
                    P_t = posterior(L_sm, 0.17)
                for t_idx, tag in ((0, "t1"), (4, "t5")):
                    m = metrics_full(L_hist[t_idx], ids, util, S)
                    key = f"L_align_{tag}_{zname}_p{p_conf}"
                    tracks[key] = {**m, "L": L_hist[t_idx]}
                    if best_arm is None or m["hybrid_S_OCF"] > best_arm["hybrid_S_OCF"]:
                        best_arm = {**m, "key": key, "L": L_hist[t_idx]}
        # QAP
        Gs = row_norm(f["X_s4"]) @ row_norm(f["X_s4"]).T
        Gz = row_norm(f["Z_src"]) @ row_norm(f["Z_src"]).T

        def st(A):
            A = A.astype(np.float64)
            return ((A - A.mean()) / (A.std() + 1e-8)).astype(np.float32)

        L_qap = scale_match_med(st(Gs) @ P @ st(Gz).T, f["ref_med"])
        m_qap = metrics_full(L_qap, ids, util, S)
        # NegCtrl
        Z_shuf = f["Z_src"][np.random.default_rng(4242).permutation(2408)]
        P_t = P.copy()
        L_neg = None
        for t in range(1, 6):
            w = np.power(np.maximum(P_t.max(1), 0.0), 0.5)
            w = w / (w.mean() + 1e-12)
            Y = P_t @ Z_shuf
            lam = pick_lambda_unlabeled(f["Xa"], Y, w, f["Xb"])
            L_neg, _, _ = align_step(f["X_s4"], Z_shuf, P_t, lam=lam, p_conf=0.5, X_fit=f["Xa"])
            L_neg = scale_match_med(L_neg, f["ref_med"])
            P_t = posterior(L_neg, 0.17)
        m_neg = metrics_full(L_neg, ids, util, S)
        assert m_neg["hybrid_S_OCF"] <= 19.0, f"NegCtrl fail {mouse}: {m_neg['hybrid_S_OCF']}"

        m_t21 = metrics_full(f["L_t21"], ids, util, S)
        # pick canonical t1/t5 from Z_src p=0.5
        L_t1 = tracks["L_align_t1_Z_src_p0.5"]["L"]
        L_t5 = tracks["L_align_t5_Z_src_p0.5"]["L"]
        step2[mouse] = dict(
            T2_1_anchor=m_t21,
            L_align_t1_STANDALONE=metrics_full(L_t1, ids, util, S),
            L_align_t5_STANDALONE=metrics_full(L_t5, ids, util, S),
            L_align_BEST=best_arm,
            L_qap_STANDALONE=m_qap,
            NegCtrl_shuffled_Z=m_neg,
        )
        L_store[mouse] = dict(t1=L_t1, t5=L_t5, best=best_arm["L"], t21=f["L_t21"])
        log(
            f"{mouse} t1_hyb={step2[mouse]['L_align_t1_STANDALONE']['hybrid_S_OCF']:.3f} "
            f"t5={step2[mouse]['L_align_t5_STANDALONE']['hybrid_S_OCF']:.3f} "
            f"best={best_arm['hybrid_S_OCF']:.3f} qap={m_qap['hybrid_S_OCF']:.3f} neg={m_neg['hybrid_S_OCF']:.3f}"
        )

    t21_mean = 0.5 * (step2["mice1"]["T2_1_anchor"]["hybrid_S_OCF"] + step2["mice2"]["T2_1_anchor"]["hybrid_S_OCF"])
    best_mean = 0.5 * (step2["mice1"]["L_align_BEST"]["hybrid_S_OCF"] + step2["mice2"]["L_align_BEST"]["hybrid_S_OCF"])
    do_png = best_mean > t21_mean

    png = None
    if do_png:
        log("standalone beat T2_1 on hybrid_S — official PNG once…")
        from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

        img = np.load(root / "train/pictures.npz")["images"]
        pix = ((img >= 128) * 255).astype(np.uint8)
        memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match/t2_pairs0.npz")
        memo.path = CACHE / "png_f0_v2.npz"
        png = {}
        for mouse in MICE:
            L = L_store[mouse]["best"]
            P = posterior(L, 0.17)
            pred = ids[(P @ util.T).argmax(1)]
            sc = np.asarray(eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=8), np.float64)
            png[mouse] = float(sc.mean())
            # T2_1 PNG for delta
            P0 = posterior(L_store[mouse]["t21"], 0.17)
            pred0 = ids[(P0 @ util.T).argmax(1)]
            sc0 = np.asarray(eval_ocf_closed_bank(pred0, ids, pix, memo, n_workers=8), np.float64)
            png[f"{mouse}_t21"] = float(sc0.mean())
        png["mean"] = 0.5 * (png["mice1"] + png["mice2"])
        png["mean_t21"] = 0.5 * (png["mice1_t21"] + png["mice2_t21"])

    print("\n=== STEP2 Pre-Run Assertions + Standalone Fold-0 (2408) ===")
    print(f"row_perm_max_diff={max_delta:.3e}")
    print(
        f"NegCtrl_shuffled_Z hybrid_S = "
        f"{step2['mice1']['NegCtrl_shuffled_Z']['hybrid_S_OCF']:.3f} / "
        f"{step2['mice2']['NegCtrl_shuffled_Z']['hybrid_S_OCF']:.3f}"
    )
    print(
        f"{'arm':28s} | {'m1_Top1%':>8} | {'m1_R100%':>8} | {'m2_Top1%':>8} | {'m2_R100%':>8} | "
        f"{'hyb_mean':>8} | {'PNG':>8} | {'Δ_vs_T2_1':>9}"
    )
    for name in (
        "T2_1_anchor",
        "L_align_t1_STANDALONE",
        "L_align_t5_STANDALONE",
        "L_qap_STANDALONE",
        "NegCtrl_shuffled_Z",
    ):
        m1, m2 = step2["mice1"][name], step2["mice2"][name]
        mean = 0.5 * (m1["hybrid_S_OCF"] + m2["hybrid_S_OCF"])
        dlt = mean - t21_mean
        png_s = "-"
        if do_png and name == "T2_1_anchor":
            png_s = f"{png['mean_t21']:.3f}"
        print(
            f"{name:28s} | {100*m1['top1']:8.2f} | {100*m1['r_at_100']:8.2f} | "
            f"{100*m2['top1']:8.2f} | {100*m2['r_at_100']:8.2f} | "
            f"{mean:8.3f} | {png_s:>8} | {dlt:+9.3f}"
        )
    # BEST row
    m1b, m2b = step2["mice1"]["L_align_BEST"], step2["mice2"]["L_align_BEST"]
    mean_b = 0.5 * (m1b["hybrid_S_OCF"] + m2b["hybrid_S_OCF"])
    png_s = f"{png['mean']:.3f}" if do_png else "-"
    print(
        f"{'L_align_BEST_STANDALONE':28s} | {100*m1b['top1']:8.2f} | {100*m1b['r_at_100']:8.2f} | "
        f"{100*m2b['top1']:8.2f} | {100*m2b['r_at_100']:8.2f} | "
        f"{mean_b:8.3f} | {png_s:>8} | {mean_b - t21_mean:+9.3f}"
    )

    if do_png and png["mean"] >= T2_1_ANCHOR + 2.0:
        verdict = "BREAKTHROUGH"
    elif do_png and png["mean"] >= T2_1_ANCHOR + 0.5:
        verdict = "PROMISING"
    elif best_mean >= t21_mean + 0.5:
        verdict = "PROMISING_HYBRID_ONLY"
    else:
        verdict = "KILL"

    report.update(
        dict(
            step2={m: {k: ({kk: vv for kk, vv in v.items() if kk != "L"} if isinstance(v, dict) else v) for k, v in step2[m].items()} for m in MICE},
            row_perm_max_diff=max_delta,
            png=png,
            verdict=verdict,
            elapsed_sec=time.time() - t0,
        )
    )
    (OUT / "REPORT_exp101_v2.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nVERDICT={verdict}")
    print("ALLOW_KAGGLE_SUBMIT=False STOP")
    log(f"wrote {OUT/'REPORT_exp101_v2.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
