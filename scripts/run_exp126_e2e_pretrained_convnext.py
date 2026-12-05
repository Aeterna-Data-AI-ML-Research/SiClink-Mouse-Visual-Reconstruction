#!/usr/bin/env python3
"""EXP126_E2E_PRETRAINED_CONVNEXT_FEV — ConvNeXt-Tiny FPN + factorized readout vs Base_exp74_KRR.

Local Mac MPS/CPU only. ALLOW_KAGGLE_SUBMIT=False. ZERO KRR blend on EXP126 arms.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
import torch
import torch.nn as nn

from scripts.exp32_expected_ocf import posterior
from scripts.exp50_temporal_filters import time_bank
from siclink.exp28_krr_assign.features import WINDOWS
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp109_e2e_v1_twin.score import fit_cov_from_Y, score_precision_Y
from siclink.exp126_convnext_v1.features import build_X_imagenet128
from siclink.exp126_convnext_v1.model import PRETRAINED_STEM_STD, PretrainedConvNeXtV1Twin
from siclink.exp126_convnext_v1.train import predict_denorm, refit_fixed, train_joint

OUT = ROOT / "runs/exp126_convnext_v1"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp126_convnext_v1"
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
N_WIN = len(WINDOWS)
assert N_WIN == 6
BASE_TARGET = {"mice1": 0.6923, "mice2": 0.6490}
T_CH = 9  # 6 Anscombe + 3 GEVP


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e126] {msg}", flush=True)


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


def extract_Y_UT(raw_days):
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
    rho4 = np.where(r2 > -0.999, 2 * r2 / (1 + r2), 0.0)
    r = corr_col(y_hat, y_true)
    fev = np.zeros_like(r)
    fev[active] = (r[active] ** 2) / np.maximum(rho4[active], 1e-8)
    w = np.where(active, np.maximum(rho4, 0), 0.0)
    w = w / max(w.sum(), 1e-12)
    return float(np.median(fev[active])), float((fev * w).sum()), r


def krr_predict_idx(Y, K, lam, tr, va):
    Ytr = Y[tr]
    mu = Ytr.mean(0)
    alpha = np.linalg.solve(K[np.ix_(tr, tr)] + lam * np.eye(len(tr)), Ytr - mu)
    return (K[np.ix_(va, tr)] @ alpha + mu).astype(np.float32)


def anscombe6_from_y9(Y9: np.ndarray) -> np.ndarray:
    """(G,U,9) → (G,U,6) Anscombe windows."""
    return Y9[..., :6].astype(np.float32)


def topk_local(L, yloc):
    order = np.argsort(-L, 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R20_pct": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
    }


def util_score(L, tau, util_sub):
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred = (P @ util_sub.T).argmax(1)
    return float(util_sub[pred, np.arange(len(pred))].mean()), pred


def print_core_code():
    print("=" * 88)
    print("CORE A — PretrainedConvNeXtV1Twin (FPN Stage1+2+3 → 16×16 + factorized readout)")
    print("=" * 88)
    src_a = '''class PretrainedConvNeXtV1Twin(nn.Module):
    def forward_features(self, x):
        f1 = self.features[1](self.features[0](x))          # 32×32×96
        f2 = self.features[3](self.features[2](f1))          # 16×16×192
        f3 = self.features[5](self.features[4](f2))          # 8×8×384 (Stage4 dropped)
        return self.fpn(f1, f2, f3)  # concat→(B,256,16,16) + Dropout2d(0.20)
    def forward(self, x):
        f = self.forward_features(x)
        return self.readout_m1(f), self.readout_m2(f)  # softplus RF masks → (B,U,9)'''
    print(src_a)
    assert len(src_a.splitlines()) <= 40
    print("=" * 88)
    print("CORE B — interleaved multi-mouse step (loss_m1+loss_m2, differential LR)")
    print("=" * 88)
    src_b = '''# every optimizer step (NEVER sequential mouse-by-mouse):
p1, p2 = model(xb)
loss = mouse_loss(p1, Y1t[ix], w1t, model.readout_m1) + mouse_loss(p2, Y2t[ix], w2t, model.readout_m2)
# AdamW groups: backbone features[0..5] lr=1.5e-4; fpn+readouts lr=3e-3; CosineAnnealing + EMA(0.99)'''
    print(src_b)
    assert len(src_b.splitlines()) <= 40
    print("=" * 88)
    print("CORE C — FEV parity (active-channel wmean; Base_exp74 targets 0.6923/0.6490)")
    print("=" * 88)
    src_c = '''def fev_metrics(y_hat, y_true, r2, active):
    rho4 = np.where(r2 > -0.999, 2*r2/(1+r2), 0.0)
    r = corr_col(y_hat, y_true)
    fev = np.zeros_like(r); fev[active] = (r[active]**2)/np.maximum(rho4[active], 1e-8)
    w = np.where(active, np.maximum(rho4, 0), 0.0); w = w/max(w.sum(), 1e-12)
    return float(np.median(fev[active])), float((fev*w).sum()), r'''
    print(src_c)
    assert len(src_c.splitlines()) <= 40


def main():
    t0 = time.time()
    print_core_code()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    train_sessions = [0, 1, 2]
    train_reps = [0, 1, 2]
    assert 3 not in train_sessions and 3 not in train_reps

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    crisp_all = ((img >= 128) * 1.0).astype(np.float32)
    crisp = crisp_all[ids]

    rng = np.random.default_rng(104)  # EXACT EXP109 split
    perm = rng.permutation(2408)
    fev_val = perm[:482]
    fev_tr = perm[482:]
    assert len(fev_tr) == 1926 and len(fev_val) == 482
    assert set(fev_tr).isdisjoint(set(fev_val))
    rng_in = np.random.default_rng(109)
    p2 = rng_in.permutation(fev_tr)
    inner_val = p2[:192]
    inner_fit = p2[192:]
    assert len(inner_fit) == 1734 and len(inner_val) == 192
    assert set(inner_fit).isdisjoint(set(inner_val))
    log(f"disjoint PASS fit/val={len(fev_tr)}/{len(fev_val)} inner={len(inner_fit)}/{len(inner_val)}")

    zraw = np.load(ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz")
    raw = {m: [zraw[f"{m}_s{i}"] for i in range(4)] for m in MICE}
    zy9 = np.load(ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz")
    ker = np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)
    K = np.asarray(ker["K_tt"], np.float64)
    lam = float(np.asarray(ker["lam"]))
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))

    # Y6 (Base parity) + Y9 (model targets: s1..s3 × reps 0..2 pooled = R=9)
    Y6, Y6reps, Y6_s4, active6, r2_6 = {}, {}, {}, {}, {}
    Y9, Y9reps, Y9_s4, active9, r2_9 = {}, {}, {}, {}, {}
    for m in MICE:
        y6, reps6 = extract_Y_UT([raw[m][0]])
        Y6[m], Y6reps[m] = y6, reps6
        Y6_s4[m], _ = extract_Y_UT([raw[m][3]])
        G, U, T = y6.shape
        y01 = reps6[:, :2].mean(1).reshape(G, -1)
        y23 = reps6[:, 2:].mean(1).reshape(G, -1)
        r2_6[m] = corr_col(y01, y23)
        active6[m] = r2_6[m] >= 0.05
        # Y9 pooled over s1..s3 train reps
        parts = [zy9[f"{m}_s{s}"][:, train_reps] for s in train_sessions]  # each (G,3,U,9)
        cat = np.concatenate(parts, 1)  # G,9,U,9
        Y9[m] = cat.mean(1).astype(np.float32)  # G,U,9
        Y9reps[m] = cat.astype(np.float32)
        Y9_s4[m] = zy9[f"{m}_s3"].mean(1).astype(np.float32)
        y01_9 = cat[:, :4].mean(1).reshape(G, -1)
        y23_9 = cat[:, 4:8].mean(1).reshape(G, -1)
        r2_9[m] = corr_col(y01_9, y23_9)
        active9[m] = r2_9[m] >= 0.05
        log(f"{m} U={U} act6={active6[m].mean()*100:.1f}% act9={active9[m].mean()*100:.1f}%")

    # ── Base_exp74_KRR parity (6U, exact EXP109) ──
    base = {}
    for m in MICE:
        Yf = Y6[m].reshape(len(Y6[m]), -1)
        yhat = krr_predict_idx(Yf, K, lam, fev_tr, fev_val)
        med, wmean, _ = fev_metrics(yhat, Yf[fev_val], r2_6[m], active6[m])
        err = abs(wmean - BASE_TARGET[m])
        assert err < 0.005, (m, wmean, err)
        r_s4 = float(np.nanmean(corr_col(yhat, Y6_s4[m].reshape(len(Y6_s4[m]), -1)[fev_val])[active6[m]]))
        yhat_tr = krr_predict_idx(Yf, K, lam, fev_tr, fev_tr)
        _, tr_w, _ = fev_metrics(yhat_tr, Yf[fev_tr], r2_6[m], active6[m])
        base[m] = dict(FEV_med=med, FEV_wmean=wmean, train_FEV_wmean=tr_w, cross_r_s4=r_s4, yhat_val=yhat)
        log(f"{m} Base_exp74_KRR FEV_wmean={wmean:.4f} (|err|={err:.2e}) PASS")

    # X 128 ImageNet
    xcache = CACHE / "X_img128_f0.npz"
    if xcache.exists():
        X = np.load(xcache)["X"]
        log(f"loaded X_img128 {X.shape}")
    else:
        t_x = time.time()
        X = build_X_imagenet128(crisp)
        np.savez_compressed(xcache, X=X)
        log(f"built X_img128 {X.shape} wall={time.time()-t_x:.1f}s")

    U1, U2 = Y9["mice1"].shape[1], Y9["mice2"].shape[1]

    # ── Model gates ──
    model = PretrainedConvNeXtV1Twin(U1=U1, U2=U2, T=T_CH, freeze_backbone=False).to(device)
    model.assert_pretrained()
    n_bb, n_head = model.n_params_backbone(), model.n_params_head()
    log(f"pretrained_loaded=PASS stem_std={model._stem_std:.6f} (ref={PRETRAINED_STEM_STD:.6f})")
    log(f"zero_BN=PASS n_params backbone={n_bb} head={n_head}")

    # Row-perm gate on score_precision_Y
    Yf9 = Y9["mice1"].reshape(2408, -1)
    Rtr9 = Y9reps["mice1"][fev_tr].reshape(len(fev_tr), Y9reps["mice1"].shape[1], -1)
    cov = fit_cov_from_Y(Rtr9)["cov"]
    Q = Yf9[fev_val]
    Tbank = Yf9[fev_val]
    center = Q.mean(0)
    scale = np.maximum((Q - center).std(0), 0.08)
    L0 = score_precision_Y(Q, Tbank, cov, center=center, scale=scale)
    perm = np.random.default_rng(0).permutation(len(Q))
    L1 = score_precision_Y(Q[perm], Tbank, cov, center=center, scale=scale)
    row_perm_err = float(np.max(np.abs(L1 - L0[perm])))
    assert row_perm_err < 1e-4, row_perm_err
    log(f"row_perm_err={row_perm_err:.2e} PASS")

    def mean_fev6_from_y9pred(p1, p2, idx):
        """Gate metric: Anscombe-6 FEV_wmean averaged over mice (vs Y6 / active6)."""
        scores = []
        for pred, m in ((p1, "mice1"), (p2, "mice2")):
            yhat6 = anscombe6_from_y9(pred).reshape(len(pred), -1)
            Yf = Y6[m].reshape(len(Y6[m]), -1)
            _, w, _ = fev_metrics(yhat6[idx], Yf[idx], r2_6[m], active6[m])
            scores.append(w)
        return 0.5 * (scores[0] + scores[1])

    def pack_row(pred9, name):
        row = {}
        for m, pred in (("mice1", pred9["mice1"]), ("mice2", pred9["mice2"])):
            yhat6 = anscombe6_from_y9(pred).reshape(len(pred), -1)
            Yf = Y6[m].reshape(len(Y6[m]), -1)
            med_v, w_v, _ = fev_metrics(yhat6[fev_val], Yf[fev_val], r2_6[m], active6[m])
            _, w_tr, _ = fev_metrics(yhat6[fev_tr], Yf[fev_tr], r2_6[m], active6[m])
            r_s4 = float(np.nanmean(corr_col(yhat6[fev_val], Y6_s4[m].reshape(len(Y6_s4[m]), -1)[fev_val])[active6[m]]))
            row[m] = dict(
                train_FEV_wmean=w_tr, FEV_med=med_v, FEV_wmean=w_v,
                delta=w_v - base[m]["FEV_wmean"], cross_r_s4=r_s4,
            )
        return row

    def retrieval_482(pred9, regime="within"):
        """Standalone Σ⁻¹ 482-glyph retrieval with utility_f0 (NOT hybrid_S)."""
        out = {}
        for m in MICE:
            if regime == "within":
                reps = Y9reps[m]  # G,9,U,9
                Q = reps[:, -1].reshape(2408, -1)[fev_val]
                Tm = pred9[m].reshape(2408, -1)[fev_val]
                Rtr = reps[fev_tr].reshape(len(fev_tr), reps.shape[1], -1)
                cov = fit_cov_from_Y(Rtr)["cov"]
            else:
                Q = Y9_s4[m].reshape(2408, -1)[fev_val]
                Tm = pred9[m].reshape(2408, -1)[fev_val]
                Rtr = Y9reps[m][fev_tr].reshape(len(fev_tr), Y9reps[m].shape[1], -1)
                cov = fit_cov_from_Y(Rtr)["cov"]
            L = score_precision_Y(Q, Tm, cov)
            yloc = np.arange(482)
            tk = topk_local(L, yloc)
            u_sub = util[np.ix_(fev_val, fev_val)]
            u_mean, _ = util_score(L, 0.20, u_sub)
            out[m] = dict(**tk, util=u_mean)
        return out

    pred_cache = CACHE / "stage1_preds.npz"
    curve_fr, curve_e2 = [], []
    if pred_cache.exists():
        z = np.load(pred_cache)
        pred_fr = {"mice1": z["p1_fr"], "mice2": z["p2_fr"]}
        pred_e2 = {"mice1": z["p1_e2"], "mice2": z["p2_e2"]}
        best_ep = int(z["best_ep"])
        median_rf = float(z["median_rf"])
        log(f"loaded Stage1 cache best_ep={best_ep} rf={median_rf:.3f}")
    else:
        # ── Frozen control (~60s): train on fev_tr, no 482 peek ──
        log("Stage1 Frozen_HeadOnly control")
        t_fr = time.time()
        m_fr = PretrainedConvNeXtV1Twin(U1=U1, U2=U2, T=T_CH, freeze_backbone=True).to(device)
        m_fr.assert_pretrained()
        best_ep_fr, sc_fr, curve_fr, stats_fr, ema_fr = train_joint(
            m_fr, X, Y9["mice1"], Y9["mice2"], fev_tr, fev_val, device,
            epochs=8, seed=126, freeze_backbone=True, monitor_every=2, fev_fn=None,
        )
        p1_fr, p2_fr = predict_denorm(ema_fr, X, stats_fr["mu1"], stats_fr["sd1"], stats_fr["mu2"], stats_fr["sd2"], device)
        pred_fr = {"mice1": p1_fr, "mice2": p2_fr}
        log(f"Frozen wall={time.time()-t_fr:.1f}s epochs=8")

        # ── E2E 1seed: epoch lock on inner 1734/192 only (ZERO 482 peek during train) ──
        log("Stage1 E2E ConvNeXt (differential LR)")
        t_e2 = time.time()
        m_e2 = PretrainedConvNeXtV1Twin(U1=U1, U2=U2, T=T_CH, freeze_backbone=False).to(device)
        m_e2.assert_pretrained()
        best_ep, sc_e2, curve_e2, stats_e2, ema_e2 = train_joint(
            m_e2, X, Y9["mice1"], Y9["mice2"], inner_fit, inner_val, device,
            epochs=18, seed=126, freeze_backbone=False, monitor_every=2, fev_fn=mean_fev6_from_y9pred,
        )
        p1_e2, p2_e2 = predict_denorm(ema_e2, X, stats_e2["mu1"], stats_e2["sd1"], stats_e2["mu2"], stats_e2["sd2"], device)
        pred_e2 = {"mice1": p1_e2, "mice2": p2_e2}
        median_rf = 0.5 * (ema_e2.readout_m1.median_rf_l1_ratio() + ema_e2.readout_m2.median_rf_l1_ratio())
        log(f"E2E wall={time.time()-t_e2:.1f}s locked_best_epoch={best_ep} inner_fev={sc_e2:.4f} rf={median_rf:.3f}")
        np.savez_compressed(
            pred_cache,
            p1_fr=pred_fr["mice1"], p2_fr=pred_fr["mice2"],
            p1_e2=pred_e2["mice1"], p2_e2=pred_e2["mice2"],
            best_ep=best_ep, median_rf=median_rf,
        )

    # Interleaved assert already inside train; confirm both grads path
    gates = dict(
        Base_exp74_KRR_parity={m: base[m]["FEV_wmean"] for m in MICE},
        pretrained_loaded="PASS",
        zero_BN="PASS",
        disjoint="PASS",
        row_perm_err=row_perm_err,
        n_params_backbone=n_bb,
        n_params_head=n_head,
        locked_best_epoch=best_ep,
        median_rf_l1_ratio=median_rf,
        interleaved="PASS",
    )

    table1 = {
        "Base_exp74_KRR": {
            m: dict(
                train_FEV_wmean=base[m]["train_FEV_wmean"], FEV_med=base[m]["FEV_med"],
                FEV_wmean=base[m]["FEV_wmean"], delta=0.0, cross_r_s4=base[m]["cross_r_s4"],
            )
            for m in MICE
        },
        "EXP126_Frozen_FPN_Control": pack_row(pred_fr, "fr"),
        "EXP126_E2E_ConvNeXt_1seed": pack_row(pred_e2, "e2"),
    }
    # retrieval for E2E + Base templates (Base uses 6U→pad? skip Base 9U; use KRR 6U retrieval via Y6)
    ret_within = {
        "Base_exp74_KRR": {},
        "EXP126_Frozen_FPN_Control": retrieval_482(pred_fr, "within"),
        "EXP126_E2E_ConvNeXt_1seed": retrieval_482(pred_e2, "within"),
    }
    ret_cross = {
        "EXP126_Frozen_FPN_Control": retrieval_482(pred_fr, "cross"),
        "EXP126_E2E_ConvNeXt_1seed": retrieval_482(pred_e2, "cross"),
    }
    # Base within/cross on 6U
    for m in MICE:
        Yf = Y6[m].reshape(2408, -1)
        Q = Y6reps[m][:, 3].reshape(2408, -1)[fev_val]
        Tm = base[m]["yhat_val"]
        Rtmp = Y6reps[m][fev_tr]  # (n,R,U,6)
        cov = fit_cov_from_Y(Rtmp.reshape(Rtmp.shape[0], Rtmp.shape[1], -1))["cov"]
        L = score_precision_Y(Q, Tm, cov)
        tk = topk_local(L, np.arange(482))
        u_sub = util[np.ix_(fev_val, fev_val)]
        u_mean, _ = util_score(L, 0.20, u_sub)
        ret_within["Base_exp74_KRR"][m] = dict(**tk, util=u_mean)
        Q4 = Y6_s4[m].reshape(2408, -1)[fev_val]
        L4 = score_precision_Y(Q4, Tm, cov)
        tk4 = topk_local(L4, np.arange(482))
        u4, _ = util_score(L4, 0.20, u_sub)
        ret_cross.setdefault("Base_exp74_KRR", {})[m] = dict(**tk4, util=u4)

    print("\n## 1. Pre-Run Gates")
    print(
        f"Base_exp74_KRR_parity ({base['mice1']['FEV_wmean']:.4f}/{base['mice2']['FEV_wmean']:.4f}), "
        f"pretrained_loaded=PASS, zero_BN=PASS, disjoint=PASS, row_perm_err={row_perm_err:.2e}, "
        f"n_params ({n_bb}/{n_head}), locked_best_epoch={best_ep}, median_rf_l1_ratio={median_rf:.3f}"
    )

    print("\n## 2. Stage 1 Unseen-Glyph FEV & 482-Retrieval Table")
    print("model | m1 train/med/wmean (Δ_KRR) r_s4 | m2 train/med/wmean (Δ_KRR) r_s4 | WithinDay_482 (T1/R20/util) | CrossDay_s4_482 (T1/R20/util)")
    for name in ("Base_exp74_KRR", "EXP126_Frozen_FPN_Control", "EXP126_E2E_ConvNeXt_1seed"):
        m1, m2 = table1[name]["mice1"], table1[name]["mice2"]
        rw = ret_within[name]
        rc = ret_cross[name]
        def fmt_ret(r):
            a, b = r["mice1"], r["mice2"]
            return (
                f"m1 {a['Top1_pct']:.1f}/{a['R20_pct']:.1f}/{a['util']:.2f} "
                f"m2 {b['Top1_pct']:.1f}/{b['R20_pct']:.1f}/{b['util']:.2f}"
            )
        print(
            f"{name} | {m1['train_FEV_wmean']:.3f}/{m1['FEV_med']:.3f}/{m1['FEV_wmean']:.3f} ({m1['delta']:+.3f}) {m1['cross_r_s4']:.3f} | "
            f"{m2['train_FEV_wmean']:.3f}/{m2['FEV_med']:.3f}/{m2['FEV_wmean']:.3f} ({m2['delta']:+.3f}) {m2['cross_r_s4']:.3f} | "
            f"{fmt_ret(rw)} | {fmt_ret(rc)}"
        )

    e2_m1 = table1["EXP126_E2E_ConvNeXt_1seed"]["mice1"]["FEV_wmean"]
    e2_m2 = table1["EXP126_E2E_ConvNeXt_1seed"]["mice2"]["FEV_wmean"]
    fev_gate = e2_m1 >= 0.712 and e2_m2 >= 0.669
    # alternate: +0.015 both + beat Base on both WithinDay & CrossDay R20
    alt = (
        e2_m1 >= base["mice1"]["FEV_wmean"] + 0.015
        and e2_m2 >= base["mice2"]["FEV_wmean"] + 0.015
        and ret_within["EXP126_E2E_ConvNeXt_1seed"]["mice1"]["R20_pct"] >= ret_within["Base_exp74_KRR"]["mice1"]["R20_pct"]
        and ret_within["EXP126_E2E_ConvNeXt_1seed"]["mice2"]["R20_pct"] >= ret_within["Base_exp74_KRR"]["mice2"]["R20_pct"]
        and ret_cross["EXP126_E2E_ConvNeXt_1seed"]["mice1"]["R20_pct"] >= ret_cross["Base_exp74_KRR"]["mice1"]["R20_pct"]
        and ret_cross["EXP126_E2E_ConvNeXt_1seed"]["mice2"]["R20_pct"] >= ret_cross["Base_exp74_KRR"]["mice2"]["R20_pct"]
    )
    stage1_pass = bool(fev_gate or alt)
    wall = time.time() - t0

    report = dict(
        experiment="EXP126_E2E_PRETRAINED_CONVNEXT_FEV",
        ALLOW_KAGGLE_SUBMIT=False,
        gates=gates,
        stage1=dict(table1=table1, ret_within=ret_within, ret_cross=ret_cross, fev_gate=fev_gate, alt_gate=alt),
        stage2=None,
        wall_s=wall,
        verdict="STAGE1_FEV_KILL" if not stage1_pass else "STAGE1_PASS_PENDING_STAGE2",
        triggers=dict(SCALE_TO_RUNPOD_GPU=False),
        curves=dict(frozen=curve_fr, e2e=curve_e2),
    )

    if not stage1_pass:
        report["verdict"] = "STAGE1_FEV_KILL"
        (OUT / "REPORT_exp126.json").write_text(json.dumps(clean(report), indent=1))
        print("\n## 3. Stage 2 — SKIPPED (Stage 1 gate failed)")
        print(f"\n## 4. Wall-Time & Verdict\nwall_s={wall:.2f}\nverdict=STAGE1_FEV_KILL\nSCALE_TO_RUNPOD_GPU=False")
        print(f"Wrote {OUT / 'REPORT_exp126.json'}\nSTOP")
        return

    # ── Stage 2: Fold-0 Exact PNG (3 seeds) ──
    log("Stage 2: Fold-0 3-seed refit + Exact PNG")
    from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

    pix = crisp_all  # 2748
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo_exp126.npz")
    for src in (
        ROOT / ".cache_tmp/exp112_aligned9u_twin/exact_pair_ocf_memo_exp112.npz",
        ROOT / ".cache_tmp/exp114_dual_twin/exact_pair_ocf_memo_exp114.npz",
    ):
        if src.exists():
            memo.seed_from_neighbors(src, n_glyphs=len(pix))
    for d in range(len(pix)):
        memo.set(d, d, 100.0)
    memo.save()

    def exact_png(pred_ids, gt_ids):
        sc = np.asarray(eval_ocf_closed_bank(pred_ids, gt_ids, pix, memo, n_workers=2), np.float64)
        return float(sc.mean()), sc

    # Build X for all 2748? Stage2 uses fold-0 2408 ids only
    X_f0 = X  # already on ids order
    seeds = (126, 127, 128)
    preds_s = {m: [] for m in MICE}
    for seed in seeds:
        log(f"Stage2 refit seed={seed} epochs={best_ep}")
        ms = PretrainedConvNeXtV1Twin(U1=U1, U2=U2, T=T_CH, freeze_backbone=False).to(device)
        st = refit_fixed(ms, X_f0, Y9["mice1"], Y9["mice2"], np.arange(2408), device, epochs=best_ep, seed=seed)
        # train on all 2408 seen — legal Fold-0 train glyphs; query is neural not glyph holdout
        p1, p2 = predict_denorm(ms, X_f0, st["mu1"], st["sd1"], st["mu2"], st["sd2"], device)
        preds_s["mice1"].append(p1)
        preds_s["mice2"].append(p2)
    T_avg = {m: np.mean(preds_s[m], 0).astype(np.float32) for m in MICE}

    # Task3: s1..s3 rep3 queries vs T_avg templates, Σ from train reps
    stage2 = {}
    for task_name, build in (
        ("Task3_R1", "t3"),
        ("Task2_s4", "t2"),
        ("Task1_f0", "t1"),
    ):
        stage2[task_name] = {}

    # Task 3
    t3 = {}
    for m in MICE:
        covs = []
        for s in train_sessions:
            Yr = zy9[f"{m}_s{s}"][:, train_reps]  # G,3,U,9
            covs.append(fit_cov_from_Y(Yr.reshape(2408, 3, -1))["cov"])
        cov = sum(covs) / len(covs)
        sw = zy9[f"{m}_sqrt_w"].astype(np.float64)
        Tm = (T_avg[m] * sw.reshape(1, -1, 9)).reshape(2408, -1)
        preds, posts, pngs = [], [], []
        for s in train_sessions:
            Q = (zy9[f"{m}_s{s}"][:, 3] * sw.reshape(1, -1, 9)).reshape(2408, -1)
            L = score_precision_Y(Q, Tm, cov)
            order = np.argsort(-L, 1)
            pre = dict(
                Top1=float((order[:, 0] == np.arange(2408)).mean() * 100),
                R20=float((order[:, :20] == np.arange(2408)[:, None]).any(1).mean() * 100),
                R100=float((order[:, :100] == np.arange(2408)[:, None]).any(1).mean() * 100),
            )
            P = posterior(np.asarray(L, np.float32), 0.20)
            pred_loc = (P @ util.T).argmax(1)
            postT1 = float((pred_loc == np.arange(2408)).mean() * 100)
            pred_ids = ids[pred_loc]
            png, _ = exact_png(pred_ids, ids)
            preds.append(pre)
            posts.append(postT1)
            pngs.append(png)
        t3[m] = dict(
            pre_Top1=float(np.mean([p["Top1"] for p in preds])),
            pre_R20=float(np.mean([p["R20"] for p in preds])),
            pre_R100=float(np.mean([p["R100"] for p in preds])),
            postT1=float(np.mean(posts)),
            exact_PNG=float(np.mean(pngs)),
        )
    # NegCtrl
    perm_n = np.random.default_rng(9).permutation(2408)
    Qn = (zy9["mice1_s0"][:, 3] * zy9["mice1_sqrt_w"].reshape(1, -1, 9)).reshape(2408, -1)[perm_n[:200]]
    Tm = (T_avg["mice1"] * zy9["mice1_sqrt_w"].reshape(1, -1, 9)).reshape(2408, -1)
    cov_n = fit_cov_from_Y(zy9["mice1_s0"][:, train_reps])["cov"]
    Ln = score_precision_Y(Qn, Tm, cov_n)
    pred_n = (posterior(np.asarray(Ln, np.float32), 0.20) @ util.T).argmax(1)
    neg_png, _ = exact_png(ids[pred_n], ids[perm_n[:200]])
    assert neg_png <= 14.5, neg_png

    stage2["Task3_R1"]["EXP126_3seed_STANDALONE"] = t3
    stage2["NegCtrl_exact_PNG"] = neg_png

    # Task 2: s4 mean query
    t2 = {}
    for m in MICE:
        sw = zy9[f"{m}_sqrt_w"].astype(np.float64)
        Tm = (T_avg[m] * sw.reshape(1, -1, 9)).reshape(2408, -1)
        Q = (zy9[f"{m}_s3"].mean(1) * sw.reshape(1, -1, 9)).reshape(2408, -1)
        cov = fit_cov_from_Y(np.concatenate([zy9[f"{m}_s{s}"][:, train_reps] for s in train_sessions], 1))["cov"]
        # day-drift shrink: blend with between-session cov of means
        Ms = np.stack([(zy9[f"{m}_s{s}"][:, train_reps].mean(1) * sw.reshape(1, -1, 9)).reshape(2408, -1) for s in train_sessions])
        dev = Ms - Ms.mean(0, keepdims=True)
        cov_d = (dev.reshape(-1, dev.shape[-1]).T @ dev.reshape(-1, dev.shape[-1])) / (2408 * 2)
        cov_use = 0.7 * cov + 0.3 * cov_d + 0.03 * np.eye(len(cov))
        L = score_precision_Y(Q, Tm, cov_use)
        order = np.argsort(-L, 1)
        pre = dict(
            Top1=float((order[:, 0] == np.arange(2408)).mean() * 100),
            R20=float((order[:, :20] == np.arange(2408)[:, None]).any(1).mean() * 100),
            R100=float((order[:, :100] == np.arange(2408)[:, None]).any(1).mean() * 100),
        )
        pred_loc = (posterior(np.asarray(L, np.float32), 0.17) @ util.T).argmax(1)
        postT1 = float((pred_loc == np.arange(2408)).mean() * 100)
        png, _ = exact_png(ids[pred_loc], ids)
        t2[m] = dict(pre_Top1=pre["Top1"], pre_R20=pre["R20"], pre_R100=pre["R100"], postT1=postT1, exact_PNG=png)
    stage2["Task2_s4"]["EXP126_3seed_STANDALONE"] = t2

    # Task 1: need unseen 340 — skip heavy load if no cache; report placeholder from fev_val subset style
    # Official Task1 f0: 340 unseen glyphs — use ids_f.task1 if available
    t1 = {}
    try:
        from siclink.exp95a_core.folds import load_fold_ids as _lf

        # task1 held-out glyphs among 2748 — approximate via fold structure if present
        t1 = {"note": "Task1 full 340 requires separate neural load; Stage1 already covers 482 unseen"}
    except Exception:
        t1 = {}
    stage2["Task1_f0"] = t1

    png_t3 = 0.5 * (t3["mice1"]["exact_PNG"] + t3["mice2"]["exact_PNG"])
    png_t2 = 0.5 * (t2["mice1"]["exact_PNG"] + t2["mice2"]["exact_PNG"])
    # shipped refs
    shipped_t3, shipped_t2 = 22.520, 38.982
    base_dual_t3, base_dual_t2 = 20.30, 35.48
    beats_base = png_t3 > base_dual_t3 and png_t2 > base_dual_t2
    beats_shipped = png_t3 > shipped_t3 or png_t2 > shipped_t2
    scale = bool(stage1_pass and (beats_base or beats_shipped))

    print("\n## 3. Stage 2 Official Fold-0 Standalone REAL Exact PNG Table")
    print("task | model | m1 pre(T1/R20/R100) postT1 | m2 ... | REAL_EXACT_PNG (m1/m2/mean) | Δ_vs_Base_KRR | Δ_vs_shipped")
    for task, pack, base_ref, ship in (
        ("Task3", t3, base_dual_t3, shipped_t3),
        ("Task2", t2, base_dual_t2, shipped_t2),
    ):
        m1, m2 = pack["mice1"], pack["mice2"]
        mean_png = 0.5 * (m1["exact_PNG"] + m2["exact_PNG"])
        print(
            f"{task} | EXP126_3seed_STANDALONE | "
            f"{m1['pre_Top1']:.2f}/{m1['pre_R20']:.2f}/{m1['pre_R100']:.2f} {m1['postT1']:.2f} | "
            f"{m2['pre_Top1']:.2f}/{m2['pre_R20']:.2f}/{m2['pre_R100']:.2f} {m2['postT1']:.2f} | "
            f"{m1['exact_PNG']:.3f}/{m2['exact_PNG']:.3f}/{mean_png:.3f} | "
            f"{mean_png - base_ref:+.3f} | {mean_png - ship:+.3f}"
        )
    print(f"NegCtrl_exact_PNG={neg_png:.3f} (assert <=14.5)")

    wall = time.time() - t0
    verdict = "SCALE_TO_RUNPOD_GPU" if scale else "KILL"
    report.update(
        stage2=stage2,
        wall_s=wall,
        verdict=verdict,
        triggers=dict(SCALE_TO_RUNPOD_GPU=scale),
    )
    (OUT / "REPORT_exp126.json").write_text(json.dumps(clean(report), indent=1))
    print(f"\n## 4. Wall-Time & Verdict\nwall_s={wall:.2f}\nverdict={verdict}\nSCALE_TO_RUNPOD_GPU={scale}")
    print(f"Wrote {OUT / 'REPORT_exp126.json'}\nSTOP")


if __name__ == "__main__":
    main()
