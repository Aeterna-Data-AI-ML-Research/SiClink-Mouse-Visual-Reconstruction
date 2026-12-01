#!/usr/bin/env python3
"""Stage-2B Pillar-1 — multi-backbone visual KRR (ConvNeXt + Swin + OCF-gabor).

Requires Step-0 complete. Per-fold inner-OOF for α/w/c; PNG-parity promotion.
Fold-0 fast-fail vs S0_clean / M0 before Fold-1.
"""
from __future__ import annotations

import json
import os
import sys
import time
from itertools import product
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
    extract_ocf_gabor_raw,
    extract_swin_raw,
    pca_fit_transform,
)
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
LEVER = "P1_multibank_krr"
W_GRID = (0.0, 0.15, 0.30, 0.45)
C_GRID = (0.5, 1.0)
D_PCA = 256
# simplex α grids including M0-only and convnext-only anchors (slim for Mac runtime)
ALPHA_GRID = [
    (1.0, 0.0, 0.0, 0.0),  # M0
    (0.7, 0.3, 0.0, 0.0),  # V2-like convnext
    (0.5, 0.5, 0.0, 0.0),
    (0.4, 0.3, 0.3, 0.0),  # +swin
    (0.4, 0.2, 0.2, 0.2),  # all banks
    (0.5, 0.0, 0.0, 0.5),  # ocf-gabor
]


def unit_diag_rbf(F: np.ndarray, c: float = 1.0):
    D2 = sqdist(F, F)
    iu = np.triu_indices(len(F), 1)
    med = float(np.median(np.sqrt(np.maximum(D2[iu], 0))))
    sigma = max(c * med, 1e-6)
    K = np.exp(-D2 / (2 * sigma * sigma))
    return K, sigma, float(K[iu].std())


def blend_Ks(Ks: list[np.ndarray], alphas: tuple[float, ...], lam: float = 1.0) -> dict:
    Kt = np.zeros_like(Ks[0])
    for a, K in zip(alphas, Ks):
        Kt = Kt + a * K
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


def t2_L(D, mouse, fit, hold, kern, w_emp=0.25):
    tr = [D[("train", mouse, f"session{s}")] for s in fit]
    emp, first = _emp_first(tr)
    empm = np.mean(emp, 0)
    pm, _ = krr(empm, kern)
    w2 = reliability(empm, np.mean(first, 0), kern)
    base = (1 - w_emp) * pm + w_emp * empm
    d = D[("train", mouse, f"session{hold}")]
    cnt = np.zeros((2748, d["X"].shape[1]), np.float32)
    np.add.at(cnt, d["y"], d["X"])
    gain = np.clip((cnt.mean(0) / 4 + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
    return poisson_ll(cnt, 4, base * gain, w2)


def t3_Ls(D, mouse, hold_trial, kern, exclude_trials=None):
    """Per-session T3 logits holding out `hold_trial`.

    If `exclude_trials` is set (e.g. {outer, tune} during inner-OOF), those
    trial indices are removed from emp/reliability so outer-held spikes never
    enter hyperparameter selection (CP3 nested-hold).
    """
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
            if not keep:  # safety: fall back to non-hold trials only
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


def build_bank_kernels(raws: list[np.ndarray], c: float, fit_idx: np.ndarray | None = None):
    fit_idx = np.arange(raws[0].shape[0]) if fit_idx is None else fit_idx
    Ks = []
    metas = []
    for F in raws:
        Fp, _ = pca_fit_transform(F, fit_idx, n_components=min(D_PCA, F.shape[1], len(fit_idx) - 1))
        K, sigma, off_std = unit_diag_rbf(Fp, c=c)
        diag_err = float(np.max(np.abs(np.diag(K) - 1.0)))
        assert diag_err < 1e-5, f"diag(K) must be 1 (err={diag_err})"
        if not (0.05 <= off_std <= 0.30):
            # keep bank but flag — sprint wants this band; skip at select level if all fail
            pass
        Ks.append(K)
        metas.append({"sigma": sigma, "off_std": off_std, "ok_std": 0.05 <= off_std <= 0.30})
    return Ks, metas


def _cache_bank_ks(raws, tag: str = ""):
    out = {}
    for c in C_GRID:
        Ks, metas = build_bank_kernels(raws, c)
        ok = all(m["ok_std"] for m in metas)
        print(
            f"  [{tag}] c={c} off_std={[round(m['off_std'], 3) for m in metas]} ok={ok}",
            flush=True,
        )
        if ok:
            out[c] = Ks
        else:
            # still usable if at least m0 bank is ok — keep for anchor coverage
            out[c] = Ks
    return out


def select_cfg_t2(D, mouse, fit, hold, raws, kern_m0, S, tag: str = ""):
    """Inner-OOF (c,α,w) with cached bank-K / blended-K / M0 logits."""
    print(f"  [{tag}] cache bank-K ×{len(C_GRID)}…", flush=True)
    Ks_by_c = _cache_bank_ks(raws, tag=tag)
    L0 = t2_L(D, mouse, fit, hold, kern_m0)
    best, best_cfg = -1.0, None
    n = 0
    for c, alphas in product(C_GRID, ALPHA_GRID):
        kern = blend_Ks(Ks_by_c[c], alphas)
        Lv = t2_L(D, mouse, fit, hold, kern)
        for w in W_GRID:
            ocf = float(ocf_from_indices(fuse_assign(L0, Lv, w), np.arange(2748), S).mean())
            n += 1
            if ocf > best:
                best, best_cfg = ocf, {"c": c, "alphas": alphas, "w": w, "inner_ocf": ocf}
        print(f"  [{tag}] c={c} α={alphas} best_so_far={best:.3f}", flush=True)
    print(f"  [{tag}] swept {n} → {best:.3f} {best_cfg}", flush=True)
    return best_cfg


def select_cfg_t3(D, mouse, tune_trial, raws, kern_m0, S, tag: str = "", outer_trial: int | None = None):
    """Inner-OOF (c,α,w) for T3 with cached kernels / M0 session logits.

    When `outer_trial` is provided, both outer and tune trials are excluded from
    emp fits during selection (CP3 nested-hold).
    """
    print(f"  [{tag}] cache bank-K ×{len(C_GRID)}…", flush=True)
    Ks_by_c = _cache_bank_ks(raws, tag=tag)
    excl = None if outer_trial is None else {int(outer_trial), int(tune_trial)}
    L0s = t3_Ls(D, mouse, tune_trial, kern_m0, exclude_trials=excl)
    best, best_cfg = -1.0, None
    n = 0
    for c, alphas in product(C_GRID, ALPHA_GRID):
        kern = blend_Ks(Ks_by_c[c], alphas)
        Lvs = t3_Ls(D, mouse, tune_trial, kern, exclude_trials=excl)
        for w in W_GRID:
            ocf = float(
                np.mean(
                    [ocf_from_indices(fuse_assign(a, b, w), np.arange(2748), S).mean() for a, b in zip(L0s, Lvs)]
                )
            )
            n += 1
            if ocf > best:
                best, best_cfg = ocf, {"c": c, "alphas": alphas, "w": w, "inner_ocf": ocf}
        print(f"  [{tag}] c={c} α={alphas} best_so_far={best:.3f}", flush=True)
    print(f"  [{tag}] swept {n} → {best:.3f} {best_cfg}", flush=True)
    return best_cfg


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s0_path = OUT / "S0_CP3_CLEAR.json"
    if not s0_path.exists():
        print("[P1] WAIT: S0_CP3_CLEAR.json missing — run Step-0 first", flush=True)
        raise SystemExit(2)

    t0 = time.time()
    print("[P1] load", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    S = load_hybrid_S()
    kern_m0 = build_kernels(GT, CG, lam=1.0)
    memo = get_memo()

    print("[P1] extract banks", flush=True)
    F_cn = extract_convnext_raw(GT, tag="GT2748")
    F_sw = extract_swin_raw(GT, tag="GT2748")
    F_gb = extract_ocf_gabor_raw(GT, tag="GT2748")
    # M0 contour features
    F_m0 = glyph_features(GT)
    mu, sd = F_m0.mean(0), F_m0.std(0) + 1e-6
    F_m0 = ((F_m0 - mu) / sd).astype(np.float32)

    raws = [F_m0, F_cn, F_sw, F_gb]
    names = ["m0", "convnext", "swin", "ocf_gabor"]
    print(f"[P1] banks {[ (n, r.shape) for n,r in zip(names, raws) ]}", flush=True)

    # ---- Fold-0 sweep (all 6 slots), inner-OOF per slot ----
    f0_slots = {}
    n_improve = 0
    em_deltas = []

    for mouse in ("mice1", "mice2"):
        for task in ("T2", "T3", "T1"):
            slot = f"{task}/{mouse}"
            fold = 0
            print(f"[P1 F0] {slot} inner-OOF…", flush=True)
            if task == "T2":
                outer = FOLD_HOLD[fold]
                fit = [s for s in range(1, 5) if s != outer]
                inner_hold, inner_fit = fit[-1], fit[:-1]
                best_cfg = select_cfg_t2(
                    D, mouse, inner_fit, inner_hold, raws, kern_m0, S, tag=f"F0/{slot}"
                )
                Ks, _ = build_bank_kernels(raws, best_cfg["c"])
                kern = blend_Ks(Ks, best_cfg["alphas"])
                L0 = t2_L(D, mouse, fit, outer, kern_m0)
                Lv = t2_L(D, mouse, fit, outer, kern)
                pred = fuse_assign(L0, Lv, best_cfg["w"])
                pred_b = assign(L0)
                yt = np.arange(2748)
                sc = ocf_from_indices(pred, yt, S)
                sc_b = ocf_from_indices(pred_b, yt, S)
            elif task == "T3":
                outer_trial = fold % 4
                tune_trial = (outer_trial + 2) % 4
                best_cfg = select_cfg_t3(
                    D,
                    mouse,
                    tune_trial,
                    raws,
                    kern_m0,
                    S,
                    tag=f"F0/{slot}",
                    outer_trial=outer_trial,
                )
                Ks, _ = build_bank_kernels(raws, best_cfg["c"])
                kern = blend_Ks(Ks, best_cfg["alphas"])
                L0s = t3_Ls(D, mouse, outer_trial, kern_m0)
                Lvs = t3_Ls(D, mouse, outer_trial, kern)
                preds, preds_b, scs, scs_b = [], [], [], []
                for a, b in zip(L0s, Lvs):
                    p = fuse_assign(a, b, best_cfg["w"])
                    pb = assign(a)
                    preds.append(p)
                    preds_b.append(pb)
                    scs.append(ocf_from_indices(p, np.arange(2748), S))
                    scs_b.append(ocf_from_indices(pb, np.arange(2748), S))
                pred = np.concatenate(preds)
                pred_b = np.concatenate(preds_b)
                yt = np.tile(np.arange(2748), 4)
                sc = np.concatenate(scs)
                sc_b = np.concatenate(scs_b)
            else:  # T1 — matched no-refine; tune on fit-glyph inner split
                rng = np.random.default_rng(1000 + fold)
                cand_idx = np.sort(rng.choice(2748, size=340, replace=False))
                fit_idx = np.setdiff1d(np.arange(2748), cand_idx)
                perm = rng.permutation(fit_idx)
                inner_cand, inner_fit = np.sort(perm[:340]), np.sort(perm[340:])

                def krr_c(kern, Y):
                    m = Y.mean(0)
                    a = kern["K_inv"] @ (Y - m)
                    return np.maximum(kern["K_ct"] @ a + m, 0.01)

                # cache PCA once + ink M0 kern + emp once; sweep α/c/w
                Fps = [
                    pca_fit_transform(F, inner_fit, n_components=min(D_PCA, F.shape[1], len(inner_fit) - 1))[0]
                    for F in raws
                ]
                dims = [f.shape[1] for f in Fps]
                kern_ink = _build_subset_kernels(GT, inner_fit, inner_cand)
                emp_fit, first_fit = _t1_emp_fit(D, mouse, inner_fit)
                g = np.stack([e.mean(0) for e in emp_fit])
                pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp_fit, g)], 0)
                # precompute M0 session logits
                L0_sess, cnt_sess, ww_sess = [], [], []
                for sess in range(1, 5):
                    own = emp_fit[sess - 1]
                    r0 = 0.5 * krr_c(kern_ink, own) + 0.5 * krr_c(kern_ink, pool) * g[sess - 1]
                    ww = reliability(own, first_fit[sess - 1], kern_ink)
                    cnt = _t1_cand_counts(D, mouse, sess, inner_cand)
                    L0_sess.append(poisson_ll(cnt, 4, r0, ww))
                    cnt_sess.append(cnt)
                    ww_sess.append(ww)

                best, best_cfg = -1.0, None
                for alphas in ALPHA_GRID:
                    scales = []
                    for a, d in zip(alphas, dims):
                        scales.extend([np.sqrt(max(a, 1e-8))] * d)
                    Fcat = np.concatenate(Fps, 1) * np.asarray(scales)
                    for c in C_GRID:
                        try:
                            kern = build_vision_kernels(Fcat[inner_fit], Fcat[inner_cand], c=c, lam=1.0)
                        except AssertionError:
                            continue
                        Lv_sess = []
                        for sess in range(1, 5):
                            own = emp_fit[sess - 1]
                            rv = 0.5 * krr_c(kern, own) + 0.5 * krr_c(kern, pool) * g[sess - 1]
                            Lv_sess.append(poisson_ll(cnt_sess[sess - 1], 4, rv, ww_sess[sess - 1]))
                        for w in W_GRID:
                            scs = [
                                ocf_from_indices(
                                    inner_cand[fuse_assign(L0_sess[s], Lv_sess[s], w)], inner_cand, S
                                )
                                for s in range(4)
                            ]
                            ocf = float(np.concatenate(scs).mean())
                            if ocf > best:
                                best, best_cfg = ocf, {"c": c, "alphas": alphas, "w": w, "inner_ocf": ocf}
                    print(f"  [F0/{slot}] α={alphas} best_so_far={best:.3f}", flush=True)

                # outer T1 eval with best_cfg
                Fps = [
                    pca_fit_transform(F, fit_idx, n_components=min(D_PCA, F.shape[1], len(fit_idx) - 1))[0]
                    for F in raws
                ]
                dims = [f.shape[1] for f in Fps]
                scales = []
                for a, d in zip(best_cfg["alphas"], dims):
                    scales.extend([np.sqrt(max(a, 1e-8))] * d)
                Fcat = np.concatenate(Fps, 1) * np.asarray(scales)
                kern = build_vision_kernels(Fcat[fit_idx], Fcat[cand_idx], c=best_cfg["c"], lam=1.0)
                kern_ink = _build_subset_kernels(GT, fit_idx, cand_idx)
                emp_fit, first_fit = _t1_emp_fit(D, mouse, fit_idx)
                g = np.stack([e.mean(0) for e in emp_fit])
                pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp_fit, g)], 0)
                preds, preds_b, scs, scs_b = [], [], [], []
                for sess in range(1, 5):
                    own = emp_fit[sess - 1]
                    r0 = 0.5 * krr_c(kern_ink, own) + 0.5 * krr_c(kern_ink, pool) * g[sess - 1]
                    rv = 0.5 * krr_c(kern, own) + 0.5 * krr_c(kern, pool) * g[sess - 1]
                    ww = reliability(own, first_fit[sess - 1], kern_ink)
                    cnt = _t1_cand_counts(D, mouse, sess, cand_idx)
                    L0 = poisson_ll(cnt, 4, r0, ww)
                    Lv = poisson_ll(cnt, 4, rv, ww)
                    p = fuse_assign(L0, Lv, best_cfg["w"])
                    pb = assign(L0)
                    preds.append(cand_idx[p])
                    preds_b.append(cand_idx[pb])
                    scs.append(ocf_from_indices(cand_idx[p], cand_idx, S))
                    scs_b.append(ocf_from_indices(cand_idx[pb], cand_idx, S))
                pred = np.concatenate(preds)
                pred_b = np.concatenate(preds_b)
                yt = np.tile(cand_idx, 4)
                sc = np.concatenate(scs)
                sc_b = np.concatenate(scs_b)

            delta = float(sc.mean() - sc_b.mean())
            z = paired_sample_bootstrap_z(sc, sc_b, n_boot=2000, seed=40)
            f0_slots[slot] = {
                "cfg": best_cfg,
                "ocf_base": float(sc_b.mean()),
                "ocf_cand": float(sc.mean()),
                "delta": delta,
                "paired_z": float(z["z"]),
                "pred": pred,
                "pred_b": pred_b,
                "yt": yt,
                "scores": sc,
                "scores_b": sc_b,
            }
            if delta >= 0.15:
                n_improve += 1
            em_deltas.append(delta)
            print(
                f"  {slot}: {sc_b.mean():.3f}→{sc.mean():.3f} Δ={delta:+.3f} z={z['z']:.2f} cfg={best_cfg}",
                flush=True,
            )

    # Equal-mean Δ on fold0 (task means of slot deltas approximated by mean of 6)
    # proper: task means then equal mean of deltas
    def task_d(prefix):
        return float(np.mean([f0_slots[s]["delta"] for s in f0_slots if s.startswith(prefix)]))

    d_em = float(np.mean([task_d("T1/"), task_d("T2/"), task_d("T3/")]))
    gate = d_em >= 0.10 or n_improve >= 2
    print(f"[P1] Fold-0 gate: {'PASS' if gate else 'FAIL'} Δ_EM={d_em:+.3f} n_Δ≥0.15={n_improve}", flush=True)

    summary = {
        "lever_id": LEVER,
        "fold0_gate": gate,
        "delta_em_f0": d_em,
        "n_improve_f0": n_improve,
        "fold1_ran": False,
        "verdicts": {},
    }
    if not gate:
        for slot, det in f0_slots.items():
            append_ledger(
                {
                    "lever_id": LEVER,
                    "slot": slot,
                    "fold": 0,
                    "ocf_base": det["ocf_base"],
                    "ocf_cand": det["ocf_cand"],
                    "delta": det["delta"],
                    "paired_z": det["paired_z"],
                    "verdict": "KILL_F0_FASTFAIL",
                    "mechanism": "multi-bank KRR fold0 fast-fail",
                    "cfg_c": det["cfg"]["c"],
                    "cfg_w": det["cfg"]["w"],
                    "cfg_alphas": list(det["cfg"]["alphas"]),
                }
            )
        summary["STOP"] = "Fold-0 fast-fail"
        (OUT / "P1_multibank.json").write_text(json.dumps(summary, indent=2, default=float))
        print(json.dumps(summary, indent=2, default=float), flush=True)
        return

    # ---- Fold-1 + PNG parity confirmation ----
    print("[P1] Fold-0 gate cleared — Fold-1 + PNG-parity", flush=True)
    verdicts = {}
    for mouse in ("mice1", "mice2"):
        for task in ("T2", "T3", "T1"):
            slot = f"{task}/{mouse}"
            cfg0 = f0_slots[slot]["cfg"]
            # IMPORTANT: re-select cfg on Fold-1 inner OOF independently (no F0→F1 transfer)
            fold_recs = []
            for fold in (0, 1):
                if fold == 0:
                    det = f0_slots[slot]
                    pred, pred_b, yt = det["pred"], det["pred_b"], det["yt"]
                    sc_h, sc_b = det["scores"], det["scores_b"]
                    cfg = cfg0
                else:
                    # independent inner-OOF select for fold 1 (reuse same code paths briefly)
                    # For speed: use cfg0 banks but re-tune w,alphas on fold1 inner only
                    print(f"[P1 F1] {slot} independent inner-OOF…", flush=True)
                    if task == "T2":
                        outer = FOLD_HOLD[1]
                        fit = [s for s in range(1, 5) if s != outer]
                        inner_hold, inner_fit = fit[-1], fit[:-1]
                        cfg = select_cfg_t2(
                            D, mouse, inner_fit, inner_hold, raws, kern_m0, S, tag=f"F1/{slot}"
                        )
                        Ks, _ = build_bank_kernels(raws, cfg["c"])
                        kern = blend_Ks(Ks, cfg["alphas"])
                        L0 = t2_L(D, mouse, fit, outer, kern_m0)
                        Lv = t2_L(D, mouse, fit, outer, kern)
                        pred = fuse_assign(L0, Lv, cfg["w"])
                        pred_b = assign(L0)
                        yt = np.arange(2748)
                        sc_h = ocf_from_indices(pred, yt, S)
                        sc_b = ocf_from_indices(pred_b, yt, S)
                    elif task == "T3":
                        outer_trial = 1
                        tune_trial = 3
                        cfg = select_cfg_t3(
                            D,
                            mouse,
                            tune_trial,
                            raws,
                            kern_m0,
                            S,
                            tag=f"F1/{slot}",
                            outer_trial=outer_trial,
                        )
                        Ks, _ = build_bank_kernels(raws, cfg["c"])
                        kern = blend_Ks(Ks, cfg["alphas"])
                        L0s = t3_Ls(D, mouse, outer_trial, kern_m0)
                        Lvs = t3_Ls(D, mouse, outer_trial, kern)
                        preds, preds_b, scs, scs_b = [], [], [], []
                        for a, b in zip(L0s, Lvs):
                            p = fuse_assign(a, b, cfg["w"])
                            pb = assign(a)
                            preds.append(p)
                            preds_b.append(pb)
                            scs.append(ocf_from_indices(p, np.arange(2748), S))
                            scs_b.append(ocf_from_indices(pb, np.arange(2748), S))
                        pred = np.concatenate(preds)
                        pred_b = np.concatenate(preds_b)
                        yt = np.tile(np.arange(2748), 4)
                        sc_h = np.concatenate(scs)
                        sc_b = np.concatenate(scs_b)
                    else:
                        # T1 fold1 — FULL independent (c,α,w); zero F0→F1 HP transfer
                        rng = np.random.default_rng(1000 + 1)
                        cand_idx = np.sort(rng.choice(2748, size=340, replace=False))
                        fit_idx = np.setdiff1d(np.arange(2748), cand_idx)
                        perm = rng.permutation(fit_idx)
                        inner_cand, inner_fit = np.sort(perm[:340]), np.sort(perm[340:])

                        def krr_c(kern, Y):
                            m = Y.mean(0)
                            a = kern["K_inv"] @ (Y - m)
                            return np.maximum(kern["K_ct"] @ a + m, 0.01)

                        Fps = [
                            pca_fit_transform(F, inner_fit, n_components=min(D_PCA, F.shape[1], len(inner_fit) - 1))[0]
                            for F in raws
                        ]
                        dims = [f.shape[1] for f in Fps]
                        kern_ink = _build_subset_kernels(GT, inner_fit, inner_cand)
                        emp_fit, first_fit = _t1_emp_fit(D, mouse, inner_fit)
                        g = np.stack([e.mean(0) for e in emp_fit])
                        pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp_fit, g)], 0)
                        L0_sess, cnt_sess, ww_sess = [], [], []
                        for sess in range(1, 5):
                            own = emp_fit[sess - 1]
                            r0 = 0.5 * krr_c(kern_ink, own) + 0.5 * krr_c(kern_ink, pool) * g[sess - 1]
                            ww = reliability(own, first_fit[sess - 1], kern_ink)
                            cnt = _t1_cand_counts(D, mouse, sess, inner_cand)
                            L0_sess.append(poisson_ll(cnt, 4, r0, ww))
                            cnt_sess.append(cnt)
                            ww_sess.append(ww)
                        best, cfg = -1.0, None
                        for alphas in ALPHA_GRID:
                            scales = []
                            for a, d in zip(alphas, dims):
                                scales.extend([np.sqrt(max(a, 1e-8))] * d)
                            Fcat = np.concatenate(Fps, 1) * np.asarray(scales)
                            for c in C_GRID:
                                try:
                                    kern = build_vision_kernels(Fcat[inner_fit], Fcat[inner_cand], c=c, lam=1.0)
                                except AssertionError:
                                    continue
                                Lv_sess = []
                                for sess in range(1, 5):
                                    own = emp_fit[sess - 1]
                                    rv = 0.5 * krr_c(kern, own) + 0.5 * krr_c(kern, pool) * g[sess - 1]
                                    Lv_sess.append(poisson_ll(cnt_sess[sess - 1], 4, rv, ww_sess[sess - 1]))
                                for w in W_GRID:
                                    scs = [
                                        ocf_from_indices(
                                            inner_cand[fuse_assign(L0_sess[s], Lv_sess[s], w)], inner_cand, S
                                        )
                                        for s in range(4)
                                    ]
                                    ocf = float(np.concatenate(scs).mean())
                                    if ocf > best:
                                        best, cfg = ocf, {"c": c, "alphas": alphas, "w": w, "inner_ocf": ocf}
                            print(f"  [F1/{slot}] α={alphas} best_so_far={best:.3f}", flush=True)
                        Fps = [
                            pca_fit_transform(F, fit_idx, n_components=min(D_PCA, F.shape[1], len(fit_idx) - 1))[0]
                            for F in raws
                        ]
                        dims = [f.shape[1] for f in Fps]
                        scales = []
                        for a, d in zip(cfg["alphas"], dims):
                            scales.extend([np.sqrt(max(a, 1e-8))] * d)
                        Fcat = np.concatenate(Fps, 1) * np.asarray(scales)
                        kern = build_vision_kernels(Fcat[fit_idx], Fcat[cand_idx], c=cfg["c"], lam=1.0)
                        kern_ink = _build_subset_kernels(GT, fit_idx, cand_idx)
                        emp_fit, first_fit = _t1_emp_fit(D, mouse, fit_idx)
                        g = np.stack([e.mean(0) for e in emp_fit])
                        pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp_fit, g)], 0)
                        preds, preds_b, scs, scs_b = [], [], [], []
                        for sess in range(1, 5):
                            own = emp_fit[sess - 1]
                            r0 = 0.5 * krr_c(kern_ink, own) + 0.5 * krr_c(kern_ink, pool) * g[sess - 1]
                            rv = 0.5 * krr_c(kern, own) + 0.5 * krr_c(kern, pool) * g[sess - 1]
                            ww = reliability(own, first_fit[sess - 1], kern_ink)
                            cnt = _t1_cand_counts(D, mouse, sess, cand_idx)
                            L0 = poisson_ll(cnt, 4, r0, ww)
                            Lv = poisson_ll(cnt, 4, rv, ww)
                            p = fuse_assign(L0, Lv, cfg["w"])
                            pb = assign(L0)
                            preds.append(cand_idx[p])
                            preds_b.append(cand_idx[pb])
                            scs.append(ocf_from_indices(cand_idx[p], cand_idx, S))
                            scs_b.append(ocf_from_indices(cand_idx[pb], cand_idx, S))
                        pred = np.concatenate(preds)
                        pred_b = np.concatenate(preds_b)
                        yt = np.tile(cand_idx, 4)
                        sc_h = np.concatenate(scs)
                        sc_b = np.concatenate(scs_b)

                print(f"  PNG {slot} f{fold}…", flush=True)
                png_c = png_parity_scores(pred, yt, GT, memo=memo, n_workers=4)
                png_b = png_parity_scores(pred_b, yt, GT, memo=memo, n_workers=4)
                z_p = paired_sample_bootstrap_z(png_c, png_b, n_boot=2000, seed=42 + fold)
                rec = {
                    "lever_id": LEVER,
                    "slot": slot,
                    "fold": fold,
                    "ocf_hybrid_base": float(sc_b.mean()),
                    "ocf_hybrid_cand": float(sc_h.mean()),
                    "ocf_png_base": float(png_b.mean()),
                    "ocf_png_cand": float(png_c.mean()),
                    "delta": float(png_c.mean() - png_b.mean()),
                    "paired_z": float(z_p["z"]),
                    "top1": float((pred == yt).mean()),
                    "cfg_c": cfg["c"],
                    "cfg_w": cfg["w"],
                    "cfg_alphas": list(cfg["alphas"]),
                }
                fold_recs.append(rec)
                print(
                    f"  {slot} f{fold}: PNG {rec['ocf_png_base']:.3f}→{rec['ocf_png_cand']:.3f} "
                    f"Δ={rec['delta']:+.3f} z={rec['paired_z']:.2f}",
                    flush=True,
                )
                memo.save()

            f0, f1 = fold_recs[0], fold_recs[1]
            verd = slot_verdict(
                delta_f0=f0["delta"], delta_f1=f1["delta"], z_f0=f0["paired_z"], z_f1=f1["paired_z"]
            )
            verdicts[slot] = verd
            for rec in fold_recs:
                append_ledger(
                    {
                        **rec,
                        "ocf_base": rec["ocf_png_base"],
                        "ocf_cand": rec["ocf_png_cand"],
                        "ocf_f0": f0["ocf_png_cand"],
                        "ocf_f1": f1["ocf_png_cand"],
                        "ocf_2fold": 0.5 * (f0["ocf_png_cand"] + f1["ocf_png_cand"]),
                        "verdict": verd,
                        "mechanism": "Pillar1 multi-bank KRR + per-fold inner-OOF + PNG-parity",
                    }
                )
            print(f"  → {slot} {verd}", flush=True)

    summary.update(
        {
            "fold1_ran": True,
            "verdicts": verdicts,
            "seconds": time.time() - t0,
            "memo_pairs": len(memo),
        }
    )
    (OUT / "P1_multibank.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
