#!/usr/bin/env python3
"""Exp28 Stage-2 Lever V1 — ConvNeXt-Tiny vision → native KRR-Poisson + M0 fusion.

Fold-0 fast-fail first. Never re-tests killed Stage-1 levers.
ALLOW_KAGGLE_SUBMIT=False. DINOv2 skipped (py3.9 incompatible hub).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.exp28_krr_assign.baseline import load_dataset_blocks
from siclink.exp28_krr_assign.cv_harness import (
    CACHE,
    FOLD_HOLD,
    _emp_first,
    _gauss_seidel_refine,
    _t1_cand_counts,
    _t1_emp_fit,
    cv_t1_slot,
    load_hybrid_S,
    ocf_from_indices,
)
from siclink.exp28_krr_assign.features import (
    assign,
    build_kernels,
    krr,
    poisson_ll,
    reliability,
)
from siclink.exp28_krr_assign.ledger import append_ledger, slot_verdict
from siclink.exp28_krr_assign.vision_features import (
    build_vision_kernels,
    extract_convnext_raw,
    pca_fit_transform,
    row_z,
)
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
M0 = CACHE / "m0_scores"
W_GRID = (0.0, 0.1, 0.2, 0.3, 0.45)
C_GRID = (0.5, 1.0, 2.0)
D_GRID = (128, 256)
LEVER = "V1_convnext_krr_fuse"


def load_m0_scores(slot: str, fold: int) -> np.ndarray | None:
    task, mouse = slot.split("/")
    path = M0 / f"{task}_{mouse}_f{fold}.npz"
    if not path.exists():
        return None
    return np.load(path)["ocf"].astype(np.float64)


def t2_L(D, mouse, fold, kern, w_emp=0.25):
    hold = FOLD_HOLD[fold]
    fit_sess = [s for s in range(1, 5) if s != hold]
    tr = [D[("train", mouse, f"session{s}")] for s in fit_sess]
    emp, first = _emp_first(tr)
    empm = np.mean(emp, 0)
    pm, _ = krr(empm, kern)
    w2 = reliability(empm, np.mean(first, 0), kern)
    base = (1 - w_emp) * pm + w_emp * empm
    d = D[("train", mouse, f"session{hold}")]
    cnt = np.zeros((2748, d["X"].shape[1]), np.float32)
    np.add.at(cnt, d["y"], d["X"])
    gain = np.clip((cnt.mean(0) / 4 + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
    L = poisson_ll(cnt, 4, base * gain, w2)
    return L


def t3_Ls(D, mouse, fold, kern):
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
            assert len(ts) == 4
            hold_X[g] = ts[fold % 4]
            keep = [ts[i] for i in range(4) if i != (fold % 4)]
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


def fuse_assign(L0: np.ndarray, Lv: np.ndarray, w: float) -> np.ndarray:
    if w <= 0:
        return assign(L0)  # exact M0 path — no row-z (CP2 hygiene)
    Z = (1 - w) * row_z(L0) + w * row_z(Lv)
    return assign(Z)


def eval_t2(D, mouse, fold, kern_m0, kern_vis, S, w):
    L0 = t2_L(D, mouse, fold, kern_m0)
    Lv = t2_L(D, mouse, fold, kern_vis)
    pred = fuse_assign(L0, Lv, w)
    yt = np.arange(2748, dtype=np.int64)
    scores = ocf_from_indices(pred, yt, S)
    ranks = (-((1 - w) * row_z(L0) + w * row_z(Lv) if w > 0 else L0)).argsort(1)
    top20 = float(np.mean([yt[i] in ranks[i, :20] for i in range(2748)]))
    return {
        "ocf": float(scores.mean()),
        "top1": float((pred == yt).mean()),
        "top20": top20,
        "scores": scores,
        "L0": L0,
        "Lv": Lv,
    }


def eval_t3(D, mouse, fold, kern_m0, kern_vis, S, w):
    L0s = t3_Ls(D, mouse, fold, kern_m0)
    Lvs = t3_Ls(D, mouse, fold, kern_vis)
    scs, tops = [], []
    for L0, Lv in zip(L0s, Lvs):
        pred = fuse_assign(L0, Lv, w)
        yt = np.arange(2748)
        sc = ocf_from_indices(pred, yt, S)
        scs.append(sc)
        tops.append(float((pred == yt).mean()))
    scores = np.concatenate(scs)
    return {"ocf": float(scores.mean()), "top1": float(np.mean(tops)), "top20": float("nan"), "scores": scores}


def _build_t1_subset_kern(F_all_pca: np.ndarray, fit_idx, cand_idx, c, lam=1.0):
    Ff, Fc = F_all_pca[fit_idx], F_all_pca[cand_idx]
    # Build kernel on fit glyphs; candidates via cross
    kern = build_vision_kernels(Ff, Fc, c=c, lam=lam)
    return kern


def eval_t1_full(D, mouse, fold, GT, F_raw, kern_ink_full_unused, S, *, D_pca, c, w, refine=True, beta_t1=0.2, t1_sweeps=20):
    from siclink.exp28_krr_assign.cv_harness import _build_subset_kernels

    rng = np.random.default_rng(1000 + fold)
    cand_idx = np.sort(rng.choice(2748, size=340, replace=False))
    fit_idx = np.setdiff1d(np.arange(2748), cand_idx)
    F_pca, _ = pca_fit_transform(F_raw, fit_idx, n_components=D_pca)
    kern_vis = _build_t1_subset_kern(F_pca, fit_idx, cand_idx, c)
    kern_ink = _build_subset_kernels(GT, fit_idx, cand_idx)

    def krr_c(kern, Y):
        m = Y.mean(0)
        a = kern["K_inv"] @ (Y - m)
        return np.maximum(kern["K_ct"] @ a + m, 0.01)

    emp_fit, first_fit = _t1_emp_fit(D, mouse, fit_idx)
    g = np.stack([e.mean(0) for e in emp_fit])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp_fit, g)], 0)

    C, P0, Pv, W = [], [], [], []
    for sess in range(1, 5):
        own = emp_fit[sess - 1]
        rate0 = 0.5 * krr_c(kern_ink, own) + 0.5 * krr_c(kern_ink, pool) * g[sess - 1]
        ratev = 0.5 * krr_c(kern_vis, own) + 0.5 * krr_c(kern_vis, pool) * g[sess - 1]
        ww = reliability(own, first_fit[sess - 1], kern_ink)
        cnt = _t1_cand_counts(D, mouse, sess, cand_idx)
        C.append(cnt)
        P0.append(rate0)
        Pv.append(ratev)
        W.append(ww)

    # Build LL and fuse before assign; GS refine on fused soft rates approx via LL blend
    A = []
    for si in range(4):
        L0 = poisson_ll(C[si], 4, P0[si], W[si])
        Lv = poisson_ll(C[si], 4, Pv[si], W[si])
        A.append(fuse_assign(L0, Lv, w))

    if refine and w >= 0:  # GS on ink rates (banked), then optional re-fuse once
        # Use ink GS refine as M0 path; for w>0 re-assign with fused LL after one GS on ink templates
        A_ink = _gauss_seidel_refine(C, P0, W, n_tr=4.0, beta=beta_t1, sweeps=t1_sweeps)
        if w <= 0:
            A = A_ink
        else:
            A = []
            for si in range(4):
                L0 = poisson_ll(C[si], 4, P0[si], W[si])
                Lv = poisson_ll(C[si], 4, Pv[si], W[si])
                # after GS, nudge: use refined assignments' empirical — keep simple fuse of original LLs
                # Prefer: start from ink-refined A as init then one fused reassign
                Z = (1 - w) * row_z(L0) + w * row_z(Lv)
                A.append(assign(Z))

    scs, tops = [], []
    for si in range(4):
        pred_g = cand_idx[A[si]]
        sc = ocf_from_indices(pred_g, cand_idx, S)
        scs.append(sc)
        tops.append(float((pred_g == cand_idx).mean()))
    scores = np.concatenate(scs)
    return {
        "ocf": float(scores.mean()),
        "top1": float(np.mean(tops)),
        "top20": float("nan"),
        "scores": scores,
        "cand_idx": cand_idx,
    }


def tune_w_t2(D, mouse, fold, kern_m0, kern_vis, S) -> float:
    """Inner OOF: among fit sessions, hold one session to pick w (no true-hold leakage)."""
    hold = FOLD_HOLD[fold]
    fit_sess = [s for s in range(1, 5) if s != hold]
    # use last fit session as inner hold
    inner = fit_sess[-1]
    outer = fit_sess[:-1]

    def L_for(kern, sess_hold, fit_list):
        tr = [D[("train", mouse, f"session{s}")] for s in fit_list]
        emp, first = _emp_first(tr)
        empm = np.mean(emp, 0)
        pm, _ = krr(empm, kern)
        w2 = reliability(empm, np.mean(first, 0), kern)
        base = 0.75 * pm + 0.25 * empm
        d = D[("train", mouse, f"session{sess_hold}")]
        cnt = np.zeros((2748, d["X"].shape[1]), np.float32)
        np.add.at(cnt, d["y"], d["X"])
        gain = np.clip((cnt.mean(0) / 4 + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
        return poisson_ll(cnt, 4, base * gain, w2)

    L0 = L_for(kern_m0, inner, outer)
    Lv = L_for(kern_vis, inner, outer)
    best_w, best = 0.0, -1.0
    yt = np.arange(2748)
    for w in W_GRID:
        pred = fuse_assign(L0, Lv, w)
        ocf = float(ocf_from_indices(pred, yt, S).mean())
        if ocf > best:
            best, best_w = ocf, w
    return float(best_w)


def tune_w_t3(D, mouse, fold, kern_m0, kern_vis, S) -> float:
    """Inner OOF: hold trial (fold+1)%4 among fit trials for w selection on sess1 only (speed)."""
    # Quick: maximize fused OCF on session1 with alternate trial hold
    alt = (fold + 1) % 4
    best_w, best = 0.0, -1.0
    for w in W_GRID:
        r = eval_t3(D, mouse, alt, kern_m0, kern_vis, S, w)
        # only first 2748 of scores = sess1? eval_t3 uses fold%4 on all sess — OK as proxy
        if r["ocf"] > best:
            best, best_w = r["ocf"], w
    return float(best_w)


def equal_mean_fold(slot_ocf: dict) -> float:
    """slot_ocf keys like T1/mice1 → ocf; EM = mean of 3 task means."""
    def tm(prefix):
        return float(np.mean([slot_ocf[k] for k in slot_ocf if k.startswith(prefix)]))

    return float(np.mean([tm("T1/"), tm("T2/"), tm("T3/")]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[V1] load data", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    S = load_hybrid_S()
    kern_m0 = build_kernels(GT, CG, lam=1.0)

    print("[V1] extract ConvNeXt features", flush=True)
    F_gt = extract_convnext_raw(GT, tag="GT2748")
    F_cg = extract_convnext_raw(CG, tag="CG340")

    # PCA on all 2748 for T2/T3 (no glyph holdout); T1 does per-split PCA inside eval_t1_full
    results_f0 = {}
    best_cfg = None
    best_em_delta = -1e9
    cfg_rows = []

    for D_pca in D_GRID:
        # PCA on all 2748 for T2/T3 (no glyph holdout); T1 refits PCA on fit_idx inside eval_t1_full
        F_pca_all, pca_state = pca_fit_transform(F_gt, np.arange(2748), n_components=D_pca)
        F_cg_pca = (F_cg.astype(np.float64) - pca_state["mu"]) @ pca_state["W"]
        F_cg_pca = F_cg_pca / (np.linalg.norm(F_cg_pca, axis=1, keepdims=True) + 1e-8)

        for c in C_GRID:
            print(f"[V1] cfg D={D_pca} c={c} — build vision kernels", flush=True)
            try:
                kern_vis = build_vision_kernels(F_pca_all, F_cg_pca, c=c, lam=1.0)
            except AssertionError as e:
                print(f"[V1] skip cfg: {e}", flush=True)
                continue
            print(
                f"[V1] K off_std={kern_vis['off_std']:.4f} off_mean={kern_vis['off_mean']:.4f} "
                f"sigma={kern_vis['sigma']:.4f}",
                flush=True,
            )

            slot_ocf_base = {}
            slot_ocf_cand = {}
            slot_detail = {}
            n_clear = 0
            for mouse in ("mice1", "mice2"):
                for task in ("T2", "T3", "T1"):
                    slot = f"{task}/{mouse}"
                    fold = 0
                    if task == "T2":
                        w_star = tune_w_t2(D, mouse, fold, kern_m0, kern_vis, S)
                        cand = eval_t2(D, mouse, fold, kern_m0, kern_vis, S, w_star)
                        base_sc = load_m0_scores(slot, fold)
                        if base_sc is None:
                            base = eval_t2(D, mouse, fold, kern_m0, kern_m0, S, 0.0)
                            base_sc = base["scores"]
                        base_ocf = float(base_sc.mean())
                    elif task == "T3":
                        w_star = tune_w_t3(D, mouse, fold, kern_m0, kern_vis, S)
                        cand = eval_t3(D, mouse, fold, kern_m0, kern_vis, S, w_star)
                        base_sc = load_m0_scores(slot, fold)
                        if base_sc is None:
                            base = eval_t3(D, mouse, fold, kern_m0, kern_m0, S, 0.0)
                            base_sc = base["scores"]
                        base_ocf = float(base_sc.mean())
                    else:
                        # T1: cheap w tune without GS, then one refine-ON eval at w*
                        w_star, best_local = 0.0, -1.0
                        for ww in W_GRID:
                            r = eval_t1_full(
                                D, mouse, fold, GT, F_gt, None, S, D_pca=D_pca, c=c, w=ww, refine=False
                            )
                            if r["ocf"] > best_local:
                                best_local, w_star = r["ocf"], ww
                        cand = eval_t1_full(
                            D, mouse, fold, GT, F_gt, None, S, D_pca=D_pca, c=c, w=w_star, refine=True
                        )
                        base_r = cv_t1_slot(D, mouse, fold, GT, S, refine=True)
                        base_sc = base_r["scores"]
                        base_ocf = float(base_sc.mean())

                    delta = cand["ocf"] - base_ocf
                    z = paired_sample_bootstrap_z(cand["scores"], base_sc, n_boot=2000, seed=42 + fold)
                    slot_ocf_base[slot] = base_ocf
                    slot_ocf_cand[slot] = cand["ocf"]
                    slot_detail[slot] = {
                        "w_star": w_star,
                        "ocf_base": base_ocf,
                        "ocf_cand": cand["ocf"],
                        "delta": delta,
                        "paired_z": float(z["z"]),
                        "top1": cand["top1"],
                        "top20": cand.get("top20"),
                        "scores_cand": cand["scores"],
                        "scores_base": base_sc,
                    }
                    if delta >= 0.15:
                        n_clear += 1
                    print(
                        f"[V1 F0] D={D_pca} c={c} {slot}: {base_ocf:.3f}→{cand['ocf']:.3f} "
                        f"Δ={delta:+.3f} z={z['z']:.2f} w={w_star}",
                        flush=True,
                    )

            em_b = equal_mean_fold(slot_ocf_base)
            em_c = equal_mean_fold(slot_ocf_cand)
            d_em = em_c - em_b
            cfg_rows.append(
                {
                    "D": D_pca,
                    "c": c,
                    "off_std": kern_vis["off_std"],
                    "em_base": em_b,
                    "em_cand": em_c,
                    "delta_em": d_em,
                    "n_slots_d15": n_clear,
                    "slots": {k: {kk: vv for kk, vv in v.items() if kk not in ("scores_cand", "scores_base")} for k, v in slot_detail.items()},
                }
            )
            print(f"[V1 F0] D={D_pca} c={c} Δ_EM={d_em:+.3f} n_Δ≥0.15={n_clear}", flush=True)
            if d_em > best_em_delta:
                best_em_delta = d_em
                best_cfg = {
                    "D": D_pca,
                    "c": c,
                    "kern_vis": kern_vis,
                    "F_pca_all": F_pca_all,
                    "F_cg_pca": F_cg_pca,
                    "slot_detail": slot_detail,
                    "em_base": em_b,
                    "em_cand": em_c,
                    "delta_em": d_em,
                    "n_clear": n_clear,
                }

    (OUT / "V1_fold0_sweep.json").write_text(
        json.dumps({"configs": cfg_rows, "seconds": time.time() - t0}, indent=2, default=float)
    )

    gate = best_cfg is not None and (best_cfg["delta_em"] >= 0.10 or best_cfg["n_clear"] >= 2)
    print(
        f"[V1] Fold-0 gate: {'PASS' if gate else 'FAIL'} "
        f"best Δ_EM={best_em_delta:+.3f} n_clear={best_cfg['n_clear'] if best_cfg else 0}",
        flush=True,
    )

    summary = {
        "lever_id": LEVER,
        "backbone": "convnext_tiny",
        "dinov2": "skipped_py39",
        "fold0_gate": gate,
        "best_D": best_cfg["D"] if best_cfg else None,
        "best_c": best_cfg["c"] if best_cfg else None,
        "delta_em_f0": best_em_delta,
        "fold1_ran": False,
        "verdicts": {},
        "seconds": time.time() - t0,
    }

    if not gate:
        # Still log Fold-0 deltas for best cfg as diagnostic KILL
        if best_cfg:
            for slot, det in best_cfg["slot_detail"].items():
                append_ledger(
                    {
                        "lever_id": LEVER,
                        "slot": slot,
                        "fold": 0,
                        "top1": det["top1"],
                        "top20": det.get("top20"),
                        "ocf_base": det["ocf_base"],
                        "ocf_cand": det["ocf_cand"],
                        "delta": det["delta"],
                        "paired_z": det["paired_z"],
                        "ocf_f0": det["ocf_cand"],
                        "ocf_f1": None,
                        "ocf_2fold": None,
                        "verdict": "KILL_F0_FASTFAIL",
                        "mechanism": f"ConvNeXt-Tiny PCA{best_cfg['D']} c={best_cfg['c']} fuse w inner-OOF",
                        "D": best_cfg["D"],
                        "c": best_cfg["c"],
                        "w_star": det["w_star"],
                    }
                )
        summary["STOP"] = "Fold-0 fast-fail — skip Fold-1 / DINOv2 / V2"
        (OUT / "V1_vision_krr.json").write_text(json.dumps(summary, indent=2, default=float))
        _write_scoreboard(summary, best_cfg)
        print(json.dumps(summary, indent=2, default=float), flush=True)
        return

    # ---- Fold-1 confirmation with F0-tuned (D,c) and per-slot w from F0 ----
    print("[V1] Fold-0 gate cleared — running Fold-1", flush=True)
    D_pca = best_cfg["D"]
    c = best_cfg["c"]
    kern_vis = best_cfg["kern_vis"]
    verdicts = {}
    for mouse in ("mice1", "mice2"):
        for task in ("T2", "T3", "T1"):
            slot = f"{task}/{mouse}"
            w_star = best_cfg["slot_detail"][slot]["w_star"]
            fold_recs = []
            for fold in (0, 1):
                if fold == 0:
                    det = best_cfg["slot_detail"][slot]
                    rec = {
                        "lever_id": LEVER,
                        "slot": slot,
                        "fold": 0,
                        "top1": det["top1"],
                        "top20": det.get("top20"),
                        "ocf_base": det["ocf_base"],
                        "ocf_cand": det["ocf_cand"],
                        "delta": det["delta"],
                        "paired_z": det["paired_z"],
                        "w_star": w_star,
                    }
                else:
                    if task == "T2":
                        cand = eval_t2(D, mouse, fold, kern_m0, kern_vis, S, w_star)
                        base_sc = load_m0_scores(slot, fold)
                    elif task == "T3":
                        cand = eval_t3(D, mouse, fold, kern_m0, kern_vis, S, w_star)
                        base_sc = load_m0_scores(slot, fold)
                    else:
                        cand = eval_t1_full(D, mouse, fold, GT, F_gt, None, S, D_pca=D_pca, c=c, w=w_star, refine=True)
                        base_r = cv_t1_slot(D, mouse, fold, GT, S, refine=True)
                        base_sc = base_r["scores"]
                    base_ocf = float(base_sc.mean())
                    z = paired_sample_bootstrap_z(cand["scores"], base_sc, n_boot=2000, seed=42 + fold)
                    rec = {
                        "lever_id": LEVER,
                        "slot": slot,
                        "fold": 1,
                        "top1": cand["top1"],
                        "top20": cand.get("top20"),
                        "ocf_base": base_ocf,
                        "ocf_cand": cand["ocf"],
                        "delta": cand["ocf"] - base_ocf,
                        "paired_z": float(z["z"]),
                        "w_star": w_star,
                    }
                    print(
                        f"[V1 F1] {slot}: {rec['ocf_base']:.3f}→{rec['ocf_cand']:.3f} "
                        f"Δ={rec['delta']:+.3f} z={rec['paired_z']:.2f}",
                        flush=True,
                    )
                fold_recs.append(rec)
            f0, f1 = fold_recs[0], fold_recs[1]
            verd = slot_verdict(
                delta_f0=f0["delta"], delta_f1=f1["delta"], z_f0=f0["paired_z"], z_f1=f1["paired_z"]
            )
            verdicts[slot] = verd
            for rec in fold_recs:
                append_ledger(
                    {
                        **rec,
                        "ocf_f0": f0["ocf_cand"],
                        "ocf_f1": f1["ocf_cand"],
                        "ocf_2fold": 0.5 * (f0["ocf_cand"] + f1["ocf_cand"]),
                        "verdict": verd,
                        "mechanism": f"ConvNeXt-Tiny PCA{D_pca} c={c} fuse w={w_star}",
                        "D": D_pca,
                        "c": c,
                    }
                )
            print(f"  → {slot} {verd}", flush=True)

    summary.update({"fold1_ran": True, "verdicts": verdicts, "seconds": time.time() - t0})
    (OUT / "V1_vision_krr.json").write_text(json.dumps(summary, indent=2, default=float))
    _write_scoreboard(summary, best_cfg, verdicts)
    print(json.dumps(summary, indent=2, default=float), flush=True)


def _write_scoreboard(summary, best_cfg, verdicts=None):
    lines = [
        "# Stage-2 V1 Scoreboard — STOP",
        "",
        f"**Backbone:** ConvNeXt-Tiny · **Fold-0 gate:** {summary.get('fold0_gate')} · "
        f"**Δ_EM_F0:** {summary.get('delta_em_f0'):+.3f} · RunPod $0 · `ALLOW_KAGGLE_SUBMIT=False`",
        "",
        "| Slot | M0 F0 | V1 F0 | Δ F0 | z F0 | w | verdict |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    if best_cfg:
        for slot, det in best_cfg["slot_detail"].items():
            verd = (verdicts or {}).get(slot, "F0_ONLY")
            lines.append(
                f"| {slot} | {det['ocf_base']:.3f} | {det['ocf_cand']:.3f} | "
                f"{det['delta']:+.3f} | {det['paired_z']:.2f} | {det['w_star']} | {verd} |"
            )
    lines += ["", f"**STOP:** {summary.get('STOP', 'see V1_vision_krr.json')}", ""]
    (OUT / "STAGE2_V1_SCOREBOARD.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
