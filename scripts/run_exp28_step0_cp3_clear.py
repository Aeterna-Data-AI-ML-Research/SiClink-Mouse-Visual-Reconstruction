#!/usr/bin/env python3
"""Stage-2B Step-0 — clear Codex CP3 blockers (robust, checkpointed).

1. Matched T1 no-refine control (both arms)
2. Per-fold inner-OOF (D,c,w,α) — zero F0→F1 transfer
3. Hybrid gate first; PNG-parity confirmation when hybrid both-folds Δ>0
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.exp28_krr_assign.baseline import load_dataset_blocks
from siclink.exp28_krr_assign.cv_harness import (
    FOLD_HOLD,
    _build_subset_kernels,
    _emp_first,
    _t1_cand_counts,
    _t1_emp_fit,
    load_hybrid_S,
    ocf_from_indices,
)
from siclink.exp28_krr_assign.features import (
    assign,
    build_kernels,
    glyph_features,
    krr,
    poisson_ll,
    reliability,
    sqdist,
)
from siclink.exp28_krr_assign.ledger import append_ledger, slot_verdict
from siclink.exp28_krr_assign.stage2b_common import fuse_assign, get_memo, png_parity_scores
from siclink.exp28_krr_assign.vision_features import (
    build_vision_kernels,
    extract_convnext_raw,
    pca_fit_transform,
)
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
W_GRID = (0.0, 0.1, 0.2, 0.3, 0.45)
C_GRID = (0.5, 1.0)
D_GRID = (128, 256)
ALPHA_GRID = (0.0, 0.15, 0.30, 0.50)


def score_hybrid(pred, yt, S):
    return ocf_from_indices(pred, yt, S)


def t2_L_from(D, mouse, fit_sess, hold_sess, kern, w_emp=0.25):
    tr = [D[("train", mouse, f"session{s}")] for s in fit_sess]
    emp, first = _emp_first(tr)
    empm = np.mean(emp, 0)
    pm, _ = krr(empm, kern)
    w2 = reliability(empm, np.mean(first, 0), kern)
    base = (1 - w_emp) * pm + w_emp * empm
    d = D[("train", mouse, f"session{hold_sess}")]
    cnt = np.zeros((2748, d["X"].shape[1]), np.float32)
    np.add.at(cnt, d["y"], d["X"])
    gain = np.clip((cnt.mean(0) / 4 + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
    return poisson_ll(cnt, 4, base * gain, w2)


def t3_L_session(D, mouse, sess, hold_trial, kern, exclude_trials=None):
    excl = set(exclude_trials or ())
    excl.add(int(hold_trial))
    d = D[("train", mouse, f"session{sess}")]
    trials = [[] for _ in range(2748)]
    for xi, yi in zip(d["X"], d["y"]):
        trials[int(yi)].append(xi)
    hold_X = np.zeros((2748, d["X"].shape[1]), np.float32)
    emp = np.zeros_like(hold_X)
    first = np.zeros_like(hold_X)
    for g in range(2748):
        ts = trials[g]
        hold_X[g] = ts[hold_trial]
        keep = [ts[i] for i in range(4) if i not in excl]
        if not keep:
            keep = [ts[i] for i in range(4) if i != hold_trial]
        emp[g] = np.mean(keep, 0)
        first[g] = keep[0]
    own_tr, _ = krr(emp, kern)
    w = reliability(emp, first, kern)
    return poisson_ll(hold_X, 1, own_tr, w)


def t3_Ls_pool(D, mouse, hold_trial, kern, exclude_trials=None):
    excl = set(exclude_trials or ())
    excl.add(int(hold_trial))
    emps, firsts, holds = [], [], []
    for sess in range(1, 5):
        d = D[("train", mouse, f"session{sess}")]
        trials = [[] for _ in range(2748)]
        for xi, yi in zip(d["X"], d["y"]):
            trials[int(yi)].append(xi)
        hold_X = np.zeros((2748, d["X"].shape[1]), np.float32)
        emp = np.zeros_like(hold_X)
        first = np.zeros_like(hold_X)
        for g in range(2748):
            ts = trials[g]
            hold_X[g] = ts[hold_trial]
            keep = [ts[i] for i in range(4) if i not in excl]
            if not keep:
                keep = [ts[i] for i in range(4) if i != hold_trial]
            emp[g] = np.mean(keep, 0)
            first[g] = keep[0]
        emps.append(emp)
        firsts.append(first)
        holds.append(hold_X)
    g = np.stack([e.mean(0) for e in emps])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emps, g)], 0)
    pool_tr, _ = krr(pool, kern)
    out = []
    for si in range(4):
        own_tr, _ = krr(emps[si], kern)
        rate = 0.5 * own_tr + 0.5 * pool_tr * g[si]
        w = reliability(emps[si], firsts[si], kern)
        out.append(poisson_ll(holds[si], 1, rate, w))
    return out


def make_vis_kern(F_raw, D_pca, c, fit_idx=None):
    fit_idx = np.arange(len(F_raw)) if fit_idx is None else fit_idx
    Fp, _ = pca_fit_transform(F_raw, fit_idx, n_components=D_pca)
    return build_vision_kernels(Fp, c=c, lam=1.0), Fp


def blend_kernels(K_m0, K_vis, alpha, lam=1.0):
    Kt = (1 - alpha) * K_m0 + alpha * K_vis
    d = np.sqrt(np.maximum(np.diag(Kt), 1e-12))
    Kt = Kt / (d[:, None] * d[None, :])
    np.fill_diagonal(Kt, 1.0)
    half = np.random.default_rng(1).permutation(len(Kt))
    return {
        "K_tt": Kt,
        "K_ct": Kt,
        "K_inv": np.linalg.inv(Kt + lam * np.eye(len(Kt))),
        "lam": lam,
        "HA": half[: len(Kt) // 2],
        "HB": half[len(Kt) // 2 :],
    }


def inner_oof_t3_select(D, mouse, fold, F_raw, kern_m0, S):
    outer_trial = fold % 4
    tune_trial = (outer_trial + 2) % 4
    excl = {outer_trial, tune_trial}  # CP3 nested-hold: outer spikes never enter tune fits
    best, cfg = -1.0, {"D": 256, "c": 0.5, "w": 0.0}
    for Dp in D_GRID:
        for c in C_GRID:
            try:
                kern_v, _ = make_vis_kern(F_raw, Dp, c)
            except AssertionError:
                continue
            for w in W_GRID:
                scs = []
                for sess in range(1, 5):
                    L0 = t3_L_session(D, mouse, sess, tune_trial, kern_m0, exclude_trials=excl)
                    Lv = t3_L_session(D, mouse, sess, tune_trial, kern_v, exclude_trials=excl)
                    pred = fuse_assign(L0, Lv, w)
                    scs.append(score_hybrid(pred, np.arange(2748), S))
                ocf = float(np.concatenate(scs).mean())
                if ocf > best:
                    best, cfg = ocf, {"D": Dp, "c": c, "w": float(w), "inner_ocf": ocf, "tune_trial": tune_trial}
    return cfg


def inner_oof_t1_select(D, mouse, fold, GT, F_raw, S):
    rng = np.random.default_rng(1000 + fold)
    cand_idx = np.sort(rng.choice(2748, size=340, replace=False))
    fit_idx = np.setdiff1d(np.arange(2748), cand_idx)
    perm = rng.permutation(fit_idx)
    inner_cand = np.sort(perm[:340])
    inner_fit = np.sort(perm[340:])
    best, cfg = -1.0, {"D": 256, "c": 0.5, "w": 0.0}

    def t1_block_ocf(kern_ink, kern_vis, w):
        def krr_c(kern, Y):
            m = Y.mean(0)
            a = kern["K_inv"] @ (Y - m)
            return np.maximum(kern["K_ct"] @ a + m, 0.01)

        emp_fit, first_fit = _t1_emp_fit(D, mouse, inner_fit)
        g = np.stack([e.mean(0) for e in emp_fit])
        pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp_fit, g)], 0)
        scs = []
        for sess in range(1, 5):
            own = emp_fit[sess - 1]
            r0 = 0.5 * krr_c(kern_ink, own) + 0.5 * krr_c(kern_ink, pool) * g[sess - 1]
            rv = 0.5 * krr_c(kern_vis, own) + 0.5 * krr_c(kern_vis, pool) * g[sess - 1]
            ww = reliability(own, first_fit[sess - 1], kern_ink)
            cnt = _t1_cand_counts(D, mouse, sess, inner_cand)
            L0 = poisson_ll(cnt, 4, r0, ww)
            Lv = poisson_ll(cnt, 4, rv, ww)
            pred = fuse_assign(L0, Lv, w)
            scs.append(score_hybrid(inner_cand[pred], inner_cand, S))
        return float(np.concatenate(scs).mean())

    for Dp in D_GRID:
        F_pca, _ = pca_fit_transform(F_raw, inner_fit, n_components=Dp)
        for c in C_GRID:
            try:
                kern_vis = build_vision_kernels(F_pca[inner_fit], F_pca[inner_cand], c=c, lam=1.0)
            except AssertionError:
                continue
            kern_ink = _build_subset_kernels(GT, inner_fit, inner_cand)
            for w in W_GRID:
                ocf = t1_block_ocf(kern_ink, kern_vis, w)
                if ocf > best:
                    best, cfg = ocf, {"D": Dp, "c": c, "w": float(w), "inner_ocf": ocf}
    return cfg


def eval_t1_clean(D, mouse, fold, GT, F_raw, S, cfg):
    rng = np.random.default_rng(1000 + fold)
    cand_idx = np.sort(rng.choice(2748, size=340, replace=False))
    fit_idx = np.setdiff1d(np.arange(2748), cand_idx)
    Dp, c, w = cfg["D"], cfg["c"], cfg["w"]
    F_pca, _ = pca_fit_transform(F_raw, fit_idx, n_components=Dp)
    kern_vis = build_vision_kernels(F_pca[fit_idx], F_pca[cand_idx], c=c, lam=1.0)
    kern_ink = _build_subset_kernels(GT, fit_idx, cand_idx)

    def krr_c(kern, Y):
        m = Y.mean(0)
        a = kern["K_inv"] @ (Y - m)
        return np.maximum(kern["K_ct"] @ a + m, 0.01)

    emp_fit, first_fit = _t1_emp_fit(D, mouse, fit_idx)
    g = np.stack([e.mean(0) for e in emp_fit])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp_fit, g)], 0)
    preds_c, preds_b, scs_c, scs_b = [], [], [], []
    for sess in range(1, 5):
        own = emp_fit[sess - 1]
        r0 = 0.5 * krr_c(kern_ink, own) + 0.5 * krr_c(kern_ink, pool) * g[sess - 1]
        rv = 0.5 * krr_c(kern_vis, own) + 0.5 * krr_c(kern_vis, pool) * g[sess - 1]
        ww = reliability(own, first_fit[sess - 1], kern_ink)
        cnt = _t1_cand_counts(D, mouse, sess, cand_idx)
        L0 = poisson_ll(cnt, 4, r0, ww)
        Lv = poisson_ll(cnt, 4, rv, ww)
        pred_c = fuse_assign(L0, Lv, w)
        pred_b = assign(L0)
        preds_c.append(cand_idx[pred_c])
        preds_b.append(cand_idx[pred_b])
        scs_c.append(score_hybrid(cand_idx[pred_c], cand_idx, S))
        scs_b.append(score_hybrid(cand_idx[pred_b], cand_idx, S))
    return (
        np.concatenate(preds_c),
        np.tile(cand_idx, 4),
        np.concatenate(scs_c),
        np.concatenate(scs_b),
        np.concatenate(preds_b),
    )


def inner_oof_t3_alpha(D, mouse, fold, F_raw, K_m0_tt, S, D_pca, c):
    outer_trial = fold % 4
    tune_trial = (outer_trial + 2) % 4
    kern_v, _ = make_vis_kern(F_raw, D_pca, c)
    K_vis = kern_v["K_tt"]
    best_a, best = 0.0, -1.0
    for a in ALPHA_GRID:
        kern = blend_kernels(K_m0_tt, K_vis, a)
        scs = [score_hybrid(assign(t3_L_session(D, mouse, sess, tune_trial, kern)), np.arange(2748), S) for sess in range(1, 5)]
        ocf = float(np.concatenate(scs).mean())
        if ocf > best:
            best, best_a = ocf, a
    return float(best_a)


def ckpt(obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "S0_CHECKPOINT.json").write_text(json.dumps(obj, indent=2, default=float))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[S0] load", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    S = load_hybrid_S()
    kern_m0 = build_kernels(GT, CG, lam=1.0)
    F_raw = extract_convnext_raw(GT, tag="GT2748")
    memo = get_memo()
    print(f"[S0] memo={len(memo)}", flush=True)

    Ftr = glyph_features(GT)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr = (Ftr - mu) / sd
    D2 = sqdist(Ftr, Ftr)
    med = float(np.median(np.sqrt(np.maximum(D2[np.triu_indices(2748, 1)], 0))))
    K_m0_tt = np.exp(-D2 / (2 * max(med, 1e-6) ** 2))

    results = []

    # ===== Phase A: hybrid-only for all V1 slots =====
    hybrid_store = {}  # (slot, fold) -> dict with preds + hybrid scores
    for slot_task, mouse in (("T1", "mice1"), ("T1", "mice2"), ("T3", "mice1")):
        slot = f"{slot_task}/{mouse}"
        for fold in (0, 1):
            print(f"[S0-A] {slot} f{fold} inner-OOF+hybrid", flush=True)
            if slot_task == "T1":
                cfg = inner_oof_t1_select(D, mouse, fold, GT, F_raw, S)
                pred, yt, sc_h, sc_b, pred_b = eval_t1_clean(D, mouse, fold, GT, F_raw, S, cfg)
            else:
                cfg = inner_oof_t3_select(D, mouse, fold, F_raw, kern_m0, S)
                kern_v, _ = make_vis_kern(F_raw, cfg["D"], cfg["c"])
                L0s = t3_Ls_pool(D, mouse, fold % 4, kern_m0)
                Lvs = t3_Ls_pool(D, mouse, fold % 4, kern_v)
                preds, preds_b, scs, bases = [], [], [], []
                for L0, Lv in zip(L0s, Lvs):
                    p = fuse_assign(L0, Lv, cfg["w"])
                    pb = assign(L0)
                    preds.append(p)
                    preds_b.append(pb)
                    scs.append(score_hybrid(p, np.arange(2748), S))
                    bases.append(score_hybrid(pb, np.arange(2748), S))
                pred = np.concatenate(preds)
                pred_b = np.concatenate(preds_b)
                yt = np.tile(np.arange(2748), 4)
                sc_h = np.concatenate(scs)
                sc_b = np.concatenate(bases)
            z_h = paired_sample_bootstrap_z(sc_h, sc_b, n_boot=1000, seed=42 + fold)
            rec = {
                "cfg": cfg,
                "pred": pred,
                "pred_b": pred_b,
                "yt": yt,
                "sc_h": sc_h,
                "sc_b": sc_b,
                "ocf_hybrid_base": float(sc_b.mean()),
                "ocf_hybrid_cand": float(sc_h.mean()),
                "delta_hybrid": float(sc_h.mean() - sc_b.mean()),
                "paired_z_hybrid": float(z_h["z"]),
                "top1": float((pred == yt).mean()),
            }
            hybrid_store[(slot, fold)] = rec
            print(
                f"  hybrid {rec['ocf_hybrid_base']:.3f}→{rec['ocf_hybrid_cand']:.3f} "
                f"Δ={rec['delta_hybrid']:+.3f} z={rec['paired_z_hybrid']:.2f} cfg={cfg}",
                flush=True,
            )
            ckpt({"phase": "A", "done": f"{slot}/f{fold}", "n": len(hybrid_store)})
            gc.collect()

    # ===== Phase B: PNG for slots with both hybrid Δ>0 =====
    for slot_task, mouse in (("T1", "mice1"), ("T1", "mice2"), ("T3", "mice1")):
        slot = f"{slot_task}/{mouse}"
        f0, f1 = hybrid_store[(slot, 0)], hybrid_store[(slot, 1)]
        hybrid_ok = f0["delta_hybrid"] > 0 and f1["delta_hybrid"] > 0
        fold_recs = []
        for fold in (0, 1):
            h = hybrid_store[(slot, fold)]
            if hybrid_ok:
                print(f"[S0-B] PNG {slot} f{fold} (memo={len(memo)})", flush=True)
                png_c = png_parity_scores(h["pred"], h["yt"], GT, memo=memo, n_workers=2, batch_size=32)
                png_b = png_parity_scores(h["pred_b"], h["yt"], GT, memo=memo, n_workers=2, batch_size=32)
                z_p = paired_sample_bootstrap_z(png_c, png_b, n_boot=1000, seed=42 + fold)
                ocf_pb, ocf_pc = float(png_b.mean()), float(png_c.mean())
                d_png, z_png = ocf_pc - ocf_pb, float(z_p["z"])
                memo.save()
            else:
                ocf_pb = ocf_pc = d_png = z_png = None
            rec = {
                "lever_id": "S0_V1_clean",
                "slot": slot,
                "fold": fold,
                "ocf_hybrid_base": h["ocf_hybrid_base"],
                "ocf_hybrid_cand": h["ocf_hybrid_cand"],
                "delta_hybrid": h["delta_hybrid"],
                "paired_z_hybrid": h["paired_z_hybrid"],
                "ocf_png_base": ocf_pb,
                "ocf_png_cand": ocf_pc,
                "delta_png": d_png,
                "paired_z_png": z_png,
                "top1": h["top1"],
                "refine": False,
                "matched_control": True,
                "inner_oof": True,
                **{f"cfg_{k}": v for k, v in h["cfg"].items()},
            }
            fold_recs.append(rec)
            print(
                f"  {slot} f{fold}: PNG Δ={d_png} z={z_png}" if hybrid_ok else f"  {slot} f{fold}: skip PNG (hybrid gate)",
                flush=True,
            )
            gc.collect()

        f0r, f1r = fold_recs[0], fold_recs[1]
        if hybrid_ok and f0r["delta_png"] is not None:
            verd = slot_verdict(
                delta_f0=f0r["delta_png"],
                delta_f1=f1r["delta_png"],
                z_f0=f0r["paired_z_png"],
                z_f1=f1r["paired_z_png"],
            )
            use_png = True
        else:
            verd = slot_verdict(
                delta_f0=f0r["delta_hybrid"],
                delta_f1=f1r["delta_hybrid"],
                z_f0=f0r["paired_z_hybrid"],
                z_f1=f1r["paired_z_hybrid"],
            )
            # if hybrid would KEEP without PNG, force KILL (CP3 requires PNG)
            if verd == "KEEP":
                verd = "KILL_NO_PNG"
            use_png = False

        for rec in fold_recs:
            delta = rec["delta_png"] if use_png else rec["delta_hybrid"]
            z = rec["paired_z_png"] if use_png else rec["paired_z_hybrid"]
            ocf_c = rec["ocf_png_cand"] if use_png else rec["ocf_hybrid_cand"]
            ocf_b = rec["ocf_png_base"] if use_png else rec["ocf_hybrid_base"]
            append_ledger(
                {
                    **rec,
                    "ocf_base": ocf_b,
                    "ocf_cand": ocf_c,
                    "delta": delta,
                    "paired_z": z,
                    "ocf_f0": fold_recs[0]["ocf_png_cand"] if use_png else fold_recs[0]["ocf_hybrid_cand"],
                    "ocf_f1": fold_recs[1]["ocf_png_cand"] if use_png else fold_recs[1]["ocf_hybrid_cand"],
                    "ocf_2fold": 0.5
                    * (
                        (fold_recs[0]["ocf_png_cand"] if use_png else fold_recs[0]["ocf_hybrid_cand"])
                        + (fold_recs[1]["ocf_png_cand"] if use_png else fold_recs[1]["ocf_hybrid_cand"])
                    ),
                    "verdict": verd,
                    "mechanism": "CP3-clear V1 matched no-refine + per-fold inner-OOF + PNG-if-hybridΔ>0",
                    "png_used": use_png,
                }
            )
        print(f"  → {slot} {verd}", flush=True)
        results.append({"slot": slot, "verdict": verd, "folds": fold_recs, "png_used": use_png})
        ckpt({"phase": "B", "results": results})

    # ===== V2 T3/m1 =====
    slot = "T3/mice1"
    mouse = "mice1"
    fold_recs = []
    for fold in (0, 1):
        print(f"[S0-V2] {slot} f{fold}", flush=True)
        cfg = inner_oof_t3_select(D, mouse, fold, F_raw, kern_m0, S)
        alpha = inner_oof_t3_alpha(D, mouse, fold, F_raw, K_m0_tt, S, cfg["D"], cfg["c"])
        kern_v, _ = make_vis_kern(F_raw, cfg["D"], cfg["c"])
        kern = blend_kernels(K_m0_tt, kern_v["K_tt"], alpha)
        Lcs = t3_Ls_pool(D, mouse, fold % 4, kern)
        L0s = t3_Ls_pool(D, mouse, fold % 4, kern_m0)
        preds, preds_b, scs, scs_b = [], [], [], []
        for Lc, L0 in zip(Lcs, L0s):
            preds.append(assign(Lc))
            preds_b.append(assign(L0))
            scs.append(score_hybrid(preds[-1], np.arange(2748), S))
            scs_b.append(score_hybrid(preds_b[-1], np.arange(2748), S))
        pred, pred_b = np.concatenate(preds), np.concatenate(preds_b)
        yt = np.tile(np.arange(2748), 4)
        sc_h, sc_b = np.concatenate(scs), np.concatenate(scs_b)
        z_h = paired_sample_bootstrap_z(sc_h, sc_b, n_boot=1000, seed=42 + fold)
        fold_recs.append(
            {
                "cfg": {**cfg, "alpha": alpha},
                "pred": pred,
                "pred_b": pred_b,
                "yt": yt,
                "ocf_hybrid_base": float(sc_b.mean()),
                "ocf_hybrid_cand": float(sc_h.mean()),
                "delta_hybrid": float(sc_h.mean() - sc_b.mean()),
                "paired_z_hybrid": float(z_h["z"]),
                "sc_h": sc_h,
                "sc_b": sc_b,
            }
        )
        print(
            f"  hybrid Δ={fold_recs[-1]['delta_hybrid']:+.3f} z={fold_recs[-1]['paired_z_hybrid']:.2f} α={alpha}",
            flush=True,
        )

    hybrid_ok = fold_recs[0]["delta_hybrid"] > 0 and fold_recs[1]["delta_hybrid"] > 0
    out_folds = []
    for fold, h in enumerate(fold_recs):
        if hybrid_ok:
            print(f"[S0-V2] PNG f{fold}", flush=True)
            png_c = png_parity_scores(h["pred"], h["yt"], GT, memo=memo, n_workers=2, batch_size=32)
            png_b = png_parity_scores(h["pred_b"], h["yt"], GT, memo=memo, n_workers=2, batch_size=32)
            z_p = paired_sample_bootstrap_z(png_c, png_b, n_boot=1000, seed=42 + fold)
            d_png, z_png = float(png_c.mean() - png_b.mean()), float(z_p["z"])
            ocf_pb, ocf_pc = float(png_b.mean()), float(png_c.mean())
            memo.save()
        else:
            d_png = z_png = ocf_pb = ocf_pc = None
        out_folds.append(
            {
                "lever_id": "S0_V2_clean",
                "slot": slot,
                "fold": fold,
                "ocf_hybrid_base": h["ocf_hybrid_base"],
                "ocf_hybrid_cand": h["ocf_hybrid_cand"],
                "delta_hybrid": h["delta_hybrid"],
                "paired_z_hybrid": h["paired_z_hybrid"],
                "ocf_png_base": ocf_pb,
                "ocf_png_cand": ocf_pc,
                "delta_png": d_png,
                "paired_z_png": z_png,
                **{f"cfg_{k}": v for k, v in h["cfg"].items()},
            }
        )

    if hybrid_ok:
        verd = slot_verdict(
            delta_f0=out_folds[0]["delta_png"],
            delta_f1=out_folds[1]["delta_png"],
            z_f0=out_folds[0]["paired_z_png"],
            z_f1=out_folds[1]["paired_z_png"],
        )
        use_png = True
    else:
        verd = slot_verdict(
            delta_f0=out_folds[0]["delta_hybrid"],
            delta_f1=out_folds[1]["delta_hybrid"],
            z_f0=out_folds[0]["paired_z_hybrid"],
            z_f1=out_folds[1]["paired_z_hybrid"],
        )
        if verd == "KEEP":
            verd = "KILL_NO_PNG"
        use_png = False

    for rec in out_folds:
        delta = rec["delta_png"] if use_png else rec["delta_hybrid"]
        z = rec["paired_z_png"] if use_png else rec["paired_z_hybrid"]
        ocf_c = rec["ocf_png_cand"] if use_png else rec["ocf_hybrid_cand"]
        ocf_b = rec["ocf_png_base"] if use_png else rec["ocf_hybrid_base"]
        append_ledger(
            {
                **rec,
                "ocf_base": ocf_b,
                "ocf_cand": ocf_c,
                "delta": delta,
                "paired_z": z,
                "ocf_f0": out_folds[0]["ocf_png_cand"] if use_png else out_folds[0]["ocf_hybrid_cand"],
                "ocf_f1": out_folds[1]["ocf_png_cand"] if use_png else out_folds[1]["ocf_hybrid_cand"],
                "ocf_2fold": 0.5
                * (
                    (out_folds[0]["ocf_png_cand"] if use_png else out_folds[0]["ocf_hybrid_cand"])
                    + (out_folds[1]["ocf_png_cand"] if use_png else out_folds[1]["ocf_hybrid_cand"])
                ),
                "verdict": verd,
                "mechanism": "CP3-clear V2 per-fold inner-OOF α + PNG-if-hybridΔ>0",
                "png_used": use_png,
            }
        )
    print(f"  → V2 {slot} {verd}", flush=True)
    results.append({"slot": f"V2/{slot}", "verdict": verd, "folds": out_folds, "png_used": use_png})

    memo.save()
    out = {
        "step": "S0_CP3_clear",
        "seconds": time.time() - t0,
        "results": results,
        "memo_pairs": len(memo),
        "compliance": {
            "matched_t1_norefine": True,
            "per_fold_inner_oof": True,
            "png_parity_when_hybrid_positive": True,
            "ALLOW_KAGGLE_SUBMIT": False,
        },
    }
    (OUT / "S0_CP3_CLEAR.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"seconds": out["seconds"], "memo": out["memo_pairs"]}, indent=2), flush=True)
    for r in results:
        print(f"  {r['slot']}: {r['verdict']}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
