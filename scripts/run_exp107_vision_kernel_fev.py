#!/usr/bin/env python3
"""EXP107_NONLINEAR_VISION_KERNEL_FEV — standalone clean-room vision kernels vs exp74."""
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
import torch

from siclink.exp28_krr_assign.features import WINDOWS
from scripts.exp50_temporal_filters import time_bank
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp107_vision_kernel_fev.features import (
    features_k1_gabor_dist_ocf,
    features_k2_resnet18,
    features_k3_convnext,
    standardize_tr,
)
from siclink.exp107_vision_kernel_fev.kernels import (
    assert_kernel_nondeg,
    build_kernel,
    loo_mse_multitarget,
    normalize_offdiag_avg,
    select_kernel_hyperparams,
)

OUT = ROOT / "runs/exp107_vision_kernel_fev"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp107_vision_kernel_fev"
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
N_WIN = len(WINDOWS)
assert N_WIN == 6
BASE_TARGET = {"mice1": 0.6923, "mice2": 0.6490}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e107] {msg}", flush=True)


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def corr_col(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    out = np.zeros(a.shape[1], np.float64)
    m = den > 1e-12
    out[m] = (a[:, m] * b[:, m]).sum(0) / den[m]
    return out


def extract_Y_UT(raw_days: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in raw_days]
    regs = []
    for x, p in zip(raw_days, profiles):
        reg, _ = time_bank(x, p)
        G, R, D = reg.shape
        U = x.shape[2]
        assert D == U * N_WIN, (D, U, N_WIN)
        regs.append(reg.reshape(G, R, U, N_WIN))
    Y = np.mean([r.mean(1) for r in regs], 0)
    return Y.astype(np.float32), regs[0].astype(np.float32)


def fev_metrics(y_hat, y_true, r2, active):
    """Exact EXP104 FEV = r²/ρ₄ with ρ₄ = 2r₂ᵥ₂/(1+r₂ᵥ₂)."""
    rho4 = np.where(r2 > -0.999, 2 * r2 / (1 + r2), 0.0)
    r = corr_col(y_hat, y_true)
    fev = np.zeros_like(r)
    fev[active] = (r[active] ** 2) / np.maximum(rho4[active], 1e-8)
    w = np.where(active, np.maximum(rho4, 0), 0.0)
    w = w / max(w.sum(), 1e-12)
    return float(np.median(fev[active])), float((fev * w).sum()), r


def krr_predict_idx(Y: np.ndarray, K: np.ndarray, lam: float, tr: np.ndarray, va: np.ndarray) -> np.ndarray:
    Ytr = Y[tr]
    mu = Ytr.mean(0)
    Ktr = K[np.ix_(tr, tr)]
    Kvt = K[np.ix_(va, tr)]
    alpha = np.linalg.solve(Ktr + lam * np.eye(len(tr)), Ytr - mu)
    return (Kvt @ alpha + mu).astype(np.float32)


def pca_project(F: np.ndarray, tr: np.ndarray, n_comp: int = 512) -> np.ndarray:
    """PCA fit strictly on fev_tr (numpy SVD) — speeds Laplacian; does not replace vision nets."""
    n_comp = int(min(n_comp, len(tr) - 1, F.shape[1]))
    Xtr = F[tr].astype(np.float64)
    mu = Xtr.mean(0, keepdims=True)
    Xc = Xtr - mu
    # economy SVD on (n_tr, d); use XtX eigs when d large
    if Xc.shape[1] > Xc.shape[0]:
        gram = Xc @ Xc.T
        evals, evecs = np.linalg.eigh(gram)
        idx = np.argsort(evals)[::-1][:n_comp]
        # V = X^T U / sqrt(λ)
        U = evecs[:, idx]
        s = np.sqrt(np.maximum(evals[idx], 1e-12))
        components = (Xc.T @ U) / s
    else:
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        components = Vt[:n_comp].T
    return ((F.astype(np.float64) - mu) @ components).astype(np.float32)


def tune_and_build_kernel(X_all: np.ndarray, Y_flat: np.ndarray, tr: np.ndarray, name: str) -> dict:
    """Select (type, bw_mult, lam) via closed-form LOO inside fev_tr; build full K."""
    X_tr = X_all[tr]
    Y_tr = Y_flat[tr]
    mu = Y_tr.mean(0)
    Yc = Y_tr - mu
    best = select_kernel_hyperparams(X_tr, Yc)
    K_full = build_kernel(X_all, best["kernel_type"], best["bw"])
    # force exact unit diagonal (numerical)
    np.fill_diagonal(K_full, 1.0)
    od = assert_kernel_nondeg(K_full, name)
    best["offdiag_std"] = od
    best["K"] = K_full
    log(
        f"{name}: type={best['kernel_type']} bw_mult={best['bw_mult']} "
        f"lam={best['lam']} loo_mse={best['loo_mse']:.6f} offdiag_std={od:.4f}"
    )
    return best


def tune_lam_on_kernel(K: np.ndarray, Y_flat: np.ndarray, tr: np.ndarray, name: str) -> dict:
    Y_tr = Y_flat[tr] - Y_flat[tr].mean(0)
    Ktr = K[np.ix_(tr, tr)]
    best = None
    for lam in (0.1, 0.3, 1.0, 3.0, 10.0):
        mse = loo_mse_multitarget(Ktr, Y_tr, lam)
        if best is None or mse < best["loo_mse"]:
            best = {"kernel_type": "multi", "bw_mult": 1.0, "lam": lam, "loo_mse": mse}
    od = assert_kernel_nondeg(K, name)
    best["offdiag_std"] = od
    best["K"] = K
    log(f"{name}: type=multi lam={best['lam']} loo_mse={best['loo_mse']:.6f} offdiag_std={od:.4f}")
    return best


def main():
    t_all = time.time()
    report = dict(experiment="EXP107_NONLINEAR_VISION_KERNEL_FEV", ALLOW_KAGGLE_SUBMIT=False)

    # ── Pre-run code print (mandatory) ──
    print("=== PRE-RUN CODE PRINT ===", flush=True)
    print_snip(
        ROOT / "siclink/exp107_vision_kernel_fev/features.py",
        "def features_k2_resnet18",
        32,
        "(a) ResNet18 128×128 ImageNet + layer hooks",
    )
    print_snip(
        ROOT / "siclink/exp107_vision_kernel_fev/kernels.py",
        "def select_kernel_hyperparams",
        28,
        "(b) median-distance bandwidth + closed-form LOO λ",
    )
    print_snip(
        ROOT / "scripts/run_exp107_vision_kernel_fev.py",
        "def fev_metrics",
        12,
        "(c) FEV = r²/ρ₄ (EXP104 parity)",
    )

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    log(f"device={device}")

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    crisp = ((img[ids] >= 128) * 1.0).astype(np.float32)

    # Exact EXP104 unseen-glyph split
    rng = np.random.default_rng(104)
    perm = rng.permutation(2408)
    fev_val_idx = perm[:482]
    fev_tr_idx = perm[482:]
    assert len(fev_tr_idx) == 1926 and len(fev_val_idx) == 482
    assert set(fev_tr_idx).isdisjoint(set(fev_val_idx))
    log(f"leak gate: fev_tr∩fev_val=∅ (|tr|={len(fev_tr_idx)}, |val|={len(fev_val_idx)})")

    raw_path = ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz"
    assert raw_path.exists(), raw_path
    zraw = np.load(raw_path)
    raw = {m: [zraw[f"{m}_s{i}"] for i in range(4)] for m in MICE}

    ker = {
        k: np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)[k]
        for k in ("K_tt", "lam")
    }
    lam_base = float(np.asarray(ker["lam"]))
    K_base = np.asarray(ker["K_tt"], np.float64)
    np.fill_diagonal(K_base, 1.0)
    off_b = K_base[np.triu_indices(len(K_base), 1)]
    od_base = float(np.std(off_b))
    log(f"Base_exp74_KRR: lam={lam_base} offdiag_std={od_base:.4f} (reference; candidates asserted)")

    # ── Extract clean-room features ──
    t_feat = time.time()
    cache_feat = CACHE / "feats_f0.npz"
    if cache_feat.exists():
        zf = np.load(cache_feat, allow_pickle=True)
        F1 = zf["F1"]
        F2 = zf["F2"]
        F3 = zf["F3"] if "F3" in zf.files else None
        conv_status = str(zf["conv_status"])
        log(f"loaded cached features F1={F1.shape} F2={F2.shape} F3={None if F3 is None else F3.shape}")
    else:
        log("extracting K1 Gabor+Dist+OCF …")
        F1 = features_k1_gabor_dist_ocf(crisp)
        log(f"K1 shape={F1.shape}")
        log("extracting K2 ResNet18@128 …")
        F2 = features_k2_resnet18(crisp, device=device)
        log(f"K2 shape={F2.shape}")
        log("extracting K3 ConvNeXt-Tiny@128 …")
        F3, conv_status = features_k3_convnext(crisp, device=device)
        if F3 is None:
            log(conv_status)
        else:
            log(f"K3 shape={F3.shape} status={conv_status}")
        save = dict(F1=F1, F2=F2, conv_status=np.array(conv_status))
        if F3 is not None:
            save["F3"] = F3
        np.savez_compressed(cache_feat, **save)
    log(f"feature wall={time.time()-t_feat:.1f}s pretrained_convnext={conv_status}")

    # standardize + PCA (fit on fev_tr only)
    F1s = standardize_tr(F1, fev_tr_idx)
    F2s = standardize_tr(F2, fev_tr_idx)
    X1 = pca_project(F1s, fev_tr_idx, 512)
    X2 = pca_project(F2s, fev_tr_idx, 512)
    X3 = None
    if F3 is not None:
        F3s = standardize_tr(F3, fev_tr_idx)
        X3 = pca_project(F3s, fev_tr_idx, 512)

    # ── Step 1 FEV ──
    t1 = time.time()
    print("\n=== STEP1 Standalone Unseen-Glyph FEV Gate ===", flush=True)
    step1 = {"mice1": {}, "mice2": {}}
    hyper = {}
    cand_kernels = {}  # name -> {mouse-independent K, hyper}

    # Build candidate kernels once (vision features are mouse-independent)
    # Use mice1 Y for LOO hyperparam selection (same glyph geometry; Y dims differ by mouse —
    # so we MUST select hyperparams per mouse). Build K from features (mouse-indep), lam per mouse.
    for mouse in MICE:
        Y_s1, Y_s1reps = extract_Y_UT([raw[mouse][0]])
        G, U, T = Y_s1.shape
        Y_flat = Y_s1.reshape(G, -1)
        y01 = Y_s1reps[:, :2].mean(1).reshape(G, -1)
        y23 = Y_s1reps[:, 2:].mean(1).reshape(G, -1)
        r2_full = corr_col(y01, y23)
        active = r2_full >= 0.05
        log(f"{mouse} active={active.mean()*100:.1f}% U={U} T={T} D={U*T}")

        # Baseline parity
        yhat_base = krr_predict_idx(Y_flat, K_base, lam_base, fev_tr_idx, fev_val_idx)
        med_b, w_b, _ = fev_metrics(yhat_base, Y_flat[fev_val_idx], r2_full, active)
        Y4, _ = extract_Y_UT([raw[mouse][3]])
        Y4f = Y4.reshape(G, -1)
        r_s4_b = float(np.nanmean(corr_col(yhat_base, Y4f[fev_val_idx])[active]))
        err = abs(w_b - BASE_TARGET[mouse])
        assert err < 0.002, f"Base parity FAIL {mouse}: FEV_wmean={w_b:.6f} target={BASE_TARGET[mouse]} |err|={err}"
        log(f"{mouse} Base_exp74_KRR FEV_wmean={w_b:.4f} (target={BASE_TARGET[mouse]}) |err|={err:.6f} PASS")
        step1[mouse]["Base_exp74_KRR"] = dict(
            FEV_med=med_b, FEV_wmean=w_b, cross_r_s4=r_s4_b, type="rbf", lam=lam_base
        )

        mouse_hypers = {}
        for name, X in (("K1_Gabor_Dist_OCF", X1), ("K2_ResNet18_128", X2)):
            hp = tune_and_build_kernel(X, Y_flat, fev_tr_idx, f"{mouse}/{name}")
            mouse_hypers[name] = {k: v for k, v in hp.items() if k != "K"}
            yhat = krr_predict_idx(Y_flat, hp["K"], hp["lam"], fev_tr_idx, fev_val_idx)
            med, wmean, _ = fev_metrics(yhat, Y_flat[fev_val_idx], r2_full, active)
            r_s4 = float(np.nanmean(corr_col(yhat, Y4f[fev_val_idx])[active]))
            step1[mouse][name] = dict(
                FEV_med=med,
                FEV_wmean=wmean,
                cross_r_s4=r_s4,
                type=hp["kernel_type"],
                bw_mult=hp["bw_mult"],
                lam=hp["lam"],
                offdiag_std=hp["offdiag_std"],
                delta_wmean=wmean - w_b,
            )
            cand_kernels[(mouse, name)] = hp["K"]
            log(f"{mouse} {name} FEV_wmean={wmean:.4f} Δ={wmean-w_b:+.4f}")

        if X3 is not None:
            name = "K3_ConvNeXtTiny_128"
            hp = tune_and_build_kernel(X3, Y_flat, fev_tr_idx, f"{mouse}/{name}")
            mouse_hypers[name] = {k: v for k, v in hp.items() if k != "K"}
            yhat = krr_predict_idx(Y_flat, hp["K"], hp["lam"], fev_tr_idx, fev_val_idx)
            med, wmean, _ = fev_metrics(yhat, Y_flat[fev_val_idx], r2_full, active)
            r_s4 = float(np.nanmean(corr_col(yhat, Y4f[fev_val_idx])[active]))
            step1[mouse][name] = dict(
                FEV_med=med,
                FEV_wmean=wmean,
                cross_r_s4=r_s4,
                type=hp["kernel_type"],
                bw_mult=hp["bw_mult"],
                lam=hp["lam"],
                offdiag_std=hp["offdiag_std"],
                delta_wmean=wmean - w_b,
            )
            cand_kernels[(mouse, name)] = hp["K"]
            log(f"{mouse} {name} FEV_wmean={wmean:.4f} Δ={wmean-w_b:+.4f}")
        else:
            step1[mouse]["K3_ConvNeXtTiny_128"] = dict(status=conv_status, skipped=True)

        # K4: equal-offdiag-var avg of clean-room kernels (ZERO Base)
        ks = [cand_kernels[(mouse, "K1_Gabor_Dist_OCF")], cand_kernels[(mouse, "K2_ResNet18_128")]]
        if X3 is not None:
            ks.append(cand_kernels[(mouse, "K3_ConvNeXtTiny_128")])
        K4 = normalize_offdiag_avg(ks)
        hp4 = tune_lam_on_kernel(K4, Y_flat, fev_tr_idx, f"{mouse}/K4_CleanRoom_MultiKernel")
        mouse_hypers["K4_CleanRoom_MultiKernel"] = {k: v for k, v in hp4.items() if k != "K"}
        yhat = krr_predict_idx(Y_flat, hp4["K"], hp4["lam"], fev_tr_idx, fev_val_idx)
        med, wmean, _ = fev_metrics(yhat, Y_flat[fev_val_idx], r2_full, active)
        r_s4 = float(np.nanmean(corr_col(yhat, Y4f[fev_val_idx])[active]))
        step1[mouse]["K4_CleanRoom_MultiKernel"] = dict(
            FEV_med=med,
            FEV_wmean=wmean,
            cross_r_s4=r_s4,
            type="multi",
            bw_mult=1.0,
            lam=hp4["lam"],
            offdiag_std=hp4["offdiag_std"],
            delta_wmean=wmean - w_b,
        )
        log(f"{mouse} K4_CleanRoom_MultiKernel FEV_wmean={wmean:.4f} Δ={wmean-w_b:+.4f}")
        hyper[mouse] = mouse_hypers

    # Gate: any K1..K4 beats Base by ≥+0.02 on BOTH mice
    cand_names = ["K1_Gabor_Dist_OCF", "K2_ResNet18_128", "K4_CleanRoom_MultiKernel"]
    if X3 is not None:
        cand_names.insert(2, "K3_ConvNeXtTiny_128")

    print("\n-- Step1 FEV table (482 unseen glyphs, active r_2v2>=0.05) --", flush=True)
    print(
        f"{'kernel':28s} | {'type':10s} | {'m1_med/wmean (Δ)':22s} | {'m2_med/wmean (Δ)':22s} | "
        f"{'m1_r_s4':8s} | {'m2_r_s4':8s}",
        flush=True,
    )
    gate_pass = False
    winner = None
    for name in ["Base_exp74_KRR"] + cand_names:
        m1, m2 = step1["mice1"][name], step1["mice2"][name]
        if m1.get("skipped") or m2.get("skipped"):
            print(f"{name:28s} | SKIPPED ({m1.get('status', m2.get('status'))})", flush=True)
            continue
        b1 = step1["mice1"]["Base_exp74_KRR"]["FEV_wmean"]
        b2 = step1["mice2"]["Base_exp74_KRR"]["FEV_wmean"]
        d1 = m1["FEV_wmean"] - b1
        d2 = m2["FEV_wmean"] - b2
        typ = str(m1.get("type", "rbf"))
        print(
            f"{name:28s} | {typ:10s} | {m1['FEV_med']:.3f}/{m1['FEV_wmean']:.3f} ({d1:+.3f}) | "
            f"{m2['FEV_med']:.3f}/{m2['FEV_wmean']:.3f} ({d2:+.3f}) | "
            f"{m1['cross_r_s4']:8.3f} | {m2['cross_r_s4']:8.3f}",
            flush=True,
        )
        if name != "Base_exp74_KRR" and d1 >= 0.02 and d2 >= 0.02:
            gate_pass = True
            if winner is None or (m1["FEV_wmean"] + m2["FEV_wmean"]) > (
                step1["mice1"][winner]["FEV_wmean"] + step1["mice2"][winner]["FEV_wmean"]
            ):
                winner = name

    gate_str = "PASS" if gate_pass else "STEP1_FEV_KILL"
    print(f"STEP1_GATE = {gate_str}", flush=True)
    if winner:
        print(f"winner={winner}", flush=True)

    report["pre_run"] = dict(
        base_parity={
            m: dict(
                FEV_wmean=step1[m]["Base_exp74_KRR"]["FEV_wmean"],
                target=BASE_TARGET[m],
                abs_err=abs(step1[m]["Base_exp74_KRR"]["FEV_wmean"] - BASE_TARGET[m]),
            )
            for m in MICE
        },
        convnext_status=conv_status,
        fev_split=dict(n_tr=1926, n_val=482, seed=104, disjoint=True),
        hyperparams=hyper,
    )
    report["step1"] = dict(
        results=step1,
        gate=gate_str,
        winner=winner,
        wall=time.time() - t1,
        cand_names=cand_names,
    )
    log(f"Step1 wall={time.time()-t1:.1f}s")

    if not gate_pass:
        report["step2"] = "SKIPPED_STEP1_FEV_KILL"
        report["wall_total"] = time.time() - t_all
        out_path = OUT / "REPORT_exp107.json"
        out_path.write_text(json.dumps(report, indent=2, default=float))
        print(f"\n=== STOP wall={report['wall_total']:.1f}s ALLOW_KAGGLE_SUBMIT=False ===", flush=True)
        print(f"wrote {out_path}", flush=True)
        return

    # Step 2 would go here — only if gate PASS
    raise RuntimeError("Step1 PASS unexpected — implement Step2 before continuing")


if __name__ == "__main__":
    main()
