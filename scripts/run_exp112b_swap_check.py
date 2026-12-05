#!/usr/bin/env python3
"""EXP112B_SWAP_CHECK — fixed-τ decoder swap: harness bug vs real model gap (<=20s)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import signed_templates
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp111_fold0_standalone.ll import (
    build_A_session,
    build_A_unlabeled,
    exact_quad_ll,
    within_cov,
)

OUT = ROOT / "runs/exp112_aligned9u_twin"
CACHE = ROOT / ".cache_tmp/exp112_aligned9u_twin"
MICE = ("mice1", "mice2")
tr_sessions = [0, 1, 2]
tr_reps = [0, 1, 2]
T21_TARGET = {"mice1": 48.837, "mice2": 35.249}
EXP112_REP = {"T2_hybrid_mean": 36.16, "T3_hybrid_mean": 24.65}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e112b] {msg}", flush=True)


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def flat_UT(Y):
    return Y.reshape(*Y.shape[:-2], -1)


def wflat(Y, sw):
    return flat_UT(Y) * sw.reshape(1, 1, -1)


def bilinear_ll(Q, T, A):
    return Q @ (T @ A).T


def topk_pre(L, yloc=None):
    if yloc is None:
        yloc = np.arange(L.shape[0])
    order = np.argsort(-L, 1)
    return {
        "pre_T1": float((order[:, 0] == yloc).mean() * 100),
        "pre_R20": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
        "pre_R100": float((order[:, :100] == yloc[:, None]).any(1).mean() * 100),
    }


def decode_fixed(L, ids, util, S, tau):
    """T2_1 / exp70 untouched: posterior(L, tau) @ util.T — NO global_norm."""
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred_loc = (P @ util.T).argmax(1)
    pred_ids = ids[pred_loc]
    yloc = np.arange(len(L))
    order = np.argsort(-P, 1)
    post = {
        "post_T1": float((pred_loc == yloc).mean() * 100),
        "post_R20": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
        "post_R100": float((order[:, :100] == yloc[:, None]).any(1).mean() * 100),
    }
    wrong = pred_loc != yloc
    mean_wrong = float(S[pred_ids[wrong], ids[wrong]].mean()) if wrong.any() else 100.0
    row_std = L.std(1)
    p90, p10 = np.percentile(row_std, [90, 10])
    ent = float((-(P * np.log(np.maximum(P, 1e-30))).sum(1)).mean())
    return dict(
        **topk_pre(L, yloc),
        **post,
        unique=int(len(np.unique(pred_ids))),
        med_row_std=float(np.median(row_std)),
        p90_div_p10_std=float(p90 / max(p10, 1e-12)),
        mean_OCF_wrong=mean_wrong,
        hybrid_S=float(S[pred_ids, ids].mean()),
        row_entropy_P=ent,
        pred=pred_ids,
        P=P,
    )


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if k not in ("P", "pred", "L")}
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, list):
        return [clean(x) for x in o]
    return o


def main():
    t0 = time.time()
    print("=== PRE-RUN DECODER PRINT (<=25 lines) ===", flush=True)
    print_snip(ROOT / "scripts/exp32_expected_ocf.py", "def posterior", 14, "posterior")
    print_snip(ROOT / "scripts/run_exp112_tl_final.py", "def hybrid(L_norm", 6, "EXP112 decode")

    # Required caches — crash loud if missing
    twin_path = CACHE / "stage_b_T_twin.npz"
    y9_path = CACHE / "Y9_banks_f0.npz"
    oof_path = ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0.npz"
    t3p_path = ROOT / ".cache_tmp/exp93_freespace/t3_posteriors.npz"
    util_path = ROOT / "runs/exp40_expected_utility/utility_f0.npy"
    S_path = ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz"
    ker_path = ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz"
    for p in (twin_path, y9_path, oof_path, t3p_path, util_path, S_path, ker_path):
        if not p.exists():
            raise FileNotFoundError(p)

    patch_validation_folds()
    ids = load_fold_ids(0).seen.astype(np.int64)
    assert len(ids) == 2408
    util = np.asarray(np.load(util_path, mmap_mode="r"))
    S = np.load(S_path)["S"]
    oof = np.load(oof_path)
    t3p = np.load(t3p_path)
    ker = {k: np.load(ker_path, allow_pickle=True)[k] for k in ("K_tt", "K_ct", "K_inv", "lam")}
    zt = np.load(twin_path)
    T_twin = {m: zt[m].astype(np.float64) for m in MICE}
    z9 = np.load(y9_path)
    banks9 = {
        m: dict(
            Y9_sess=[z9[f"{m}_s{s}"] for s in range(4)],
            sqrt_w=z9[f"{m}_sqrt_w"].astype(np.float64),
            U=int(z9[f"{m}_U"]),
            D=int(z9[f"{m}_D"]),
        )
        for m in MICE
    }

    def emp_krr_9(m):
        stack = np.concatenate([banks9[m]["Y9_sess"][s][:, tr_reps] for s in tr_sessions], 1)
        emp = flat_UT(stack.mean(1)) * banks9[m]["sqrt_w"]
        return signed_templates(emp, ker)[0].astype(np.float64)

    T_krr = {m: emp_krr_9(m) for m in MICE}

    # ── Check 1: Task 2 s4, posterior(L, 0.17) ──
    print("\n=== CHECK1 Task2 s4 untouched posterior(L, 0.17) ===", flush=True)
    check1 = {}
    for m in MICE:
        sw = banks9[m]["sqrt_w"]
        Q = flat_UT(banks9[m]["Y9_sess"][3].mean(1)) * sw
        A = build_A_unlabeled(wflat(banks9[m]["Y9_sess"][3], sw).reshape(2408, 4, -1))
        Ls = {
            "T2_1_cached": np.asarray(oof[f"L_base_{m}"], np.float64),
            "Base_KRR_9U_rel_quad": exact_quad_ll(Q, T_krr[m], A),
            "Base_KRR_9U_rel_bilinear": bilinear_ll(Q, T_krr[m], A),
            "EXP112_9U_quad": exact_quad_ll(Q, T_twin[m], A),
            "EXP112_9U_bilinear": bilinear_ll(Q, T_twin[m], A),
        }
        check1[m] = {}
        for name, L in Ls.items():
            r = decode_fixed(L, ids, util, S, 0.17)
            check1[m][name] = r
            log(
                f"T2 {m} {name:28s} preT1={r['pre_T1']:5.1f} postT1={r['post_T1']:5.1f} "
                f"preR100={r['pre_R100']:5.1f} postR100={r['post_R100']:5.1f} "
                f"uniq={r['unique']:4d} medσ={r['med_row_std']:.3f} "
                f"p90/p10={r['p90_div_p10_std']:.2f} wrongOCF={r['mean_OCF_wrong']:.2f} "
                f"hS={r['hybrid_S']:.3f}"
            )
        # T2_1 parity
        h = check1[m]["T2_1_cached"]["hybrid_S"]
        assert abs(h - T21_TARGET[m]) < 0.05, (m, h, T21_TARGET[m])
        log(f"T2_1 parity {m} hS={h:.3f}≈{T21_TARGET[m]} PASS")

    # Compact mean table
    print(
        f"{'arm':28s} | {'preT1':>6s} {'postT1':>6s} {'preR100':>7s} {'postR100':>8s} "
        f"{'uniq':>6s} {'medσ':>6s} {'p90/10':>6s} {'wrong':>6s} {'hS':>7s}",
        flush=True,
    )
    for arm in (
        "T2_1_cached",
        "Base_KRR_9U_rel_quad",
        "Base_KRR_9U_rel_bilinear",
        "EXP112_9U_quad",
        "EXP112_9U_bilinear",
    ):
        rows = [check1[m][arm] for m in MICE]

        def avg(k):
            return 0.5 * (rows[0][k] + rows[1][k])

        print(
            f"{arm:28s} | {avg('pre_T1'):6.1f} {avg('post_T1'):6.1f} {avg('pre_R100'):7.1f} "
            f"{avg('post_R100'):8.1f} {avg('unique'):6.0f} {avg('med_row_std'):6.3f} "
            f"{avg('p90_div_p10_std'):6.2f} {avg('mean_OCF_wrong'):6.2f} {avg('hybrid_S'):7.3f}",
            flush=True,
        )

    # ── Check 2: Task 3 R=1, posterior(L, 0.20) ──
    print("\n=== CHECK2 Task3 R=1 untouched posterior(L, 0.20) ===", flush=True)
    check2 = {}
    for m in MICE:
        sw = banks9[m]["sqrt_w"]
        covs = [
            within_cov(wflat(banks9[m]["Y9_sess"][s][:, tr_reps], sw).reshape(2408, 3, -1))
            for s in tr_sessions
        ]
        mean_cov = np.mean(covs, 0)
        # stack 3 sessions × R=1
        L_blocks = {k: [] for k in (
            "Base_KRR_9U_rel_quad",
            "Base_KRR_9U_rel_bilinear",
            "EXP112_9U_quad",
            "EXP112_9U_bilinear",
        )}
        for si, s in enumerate(tr_sessions):
            Q = flat_UT(banks9[m]["Y9_sess"][s][:, 3]) * sw
            A = build_A_session(covs[si], mean_cov)
            L_blocks["Base_KRR_9U_rel_quad"].append(exact_quad_ll(Q, T_krr[m], A))
            L_blocks["Base_KRR_9U_rel_bilinear"].append(bilinear_ll(Q, T_krr[m], A))
            L_blocks["EXP112_9U_quad"].append(exact_quad_ll(Q, T_twin[m], A))
            L_blocks["EXP112_9U_bilinear"].append(bilinear_ll(Q, T_twin[m], A))
        # decode each block separately then aggregate (same as multi-block eval)
        check2[m] = {}
        for name, blocks in L_blocks.items():
            packs = [decode_fixed(Lb, ids, util, S, 0.20) for Lb in blocks]
            agg = {
                k: float(np.mean([p[k] for p in packs]))
                for k in (
                    "pre_T1",
                    "post_T1",
                    "pre_R20",
                    "post_R20",
                    "pre_R100",
                    "post_R100",
                    "unique",
                    "med_row_std",
                    "mean_OCF_wrong",
                    "hybrid_S",
                    "row_entropy_P",
                )
            }
            check2[m][name] = agg
            log(
                f"T3 {m} {name:28s} preT1={agg['pre_T1']:5.1f} postT1={agg['post_T1']:5.1f} "
                f"postR20={agg['post_R20']:5.1f} postR100={agg['post_R100']:5.1f} "
                f"uniq={agg['unique']:.0f} H={agg['row_entropy_P']:.2f} "
                f"wrongOCF={agg['mean_OCF_wrong']:.2f} hS={agg['hybrid_S']:.3f}"
            )

        # exp70 from cached posteriors (already Sinkhorn'd at their τ)
        P70 = np.asarray(t3p[f"P_{m}"], np.float32)  # 7224 × 2408
        pred70 = np.asarray(t3p[f"pred_{m}"], np.int64)
        # pred may be absolute ids or local — check
        if pred70.max() >= 2408 or not np.all(np.isin(pred70, ids)):
            # local indices into fold bank
            pred_ids70 = ids[pred70] if pred70.max() < 2408 else pred70
            pred_loc70 = pred70 if pred70.max() < 2408 else np.searchsorted(ids, pred70)
        else:
            pred_ids70 = pred70
            pred_loc70 = np.searchsorted(ids, pred70)
        # truth repeats ids 3×
        truth_ids = np.tile(ids, 3)
        truth_loc = np.tile(np.arange(2408), 3)
        order = np.argsort(-P70, 1)
        wrong = pred_loc70 != truth_loc
        check2[m]["exp70_cached"] = dict(
            pre_T1=float("nan"),  # no raw L
            post_T1=float((pred_loc70 == truth_loc).mean() * 100),
            post_R20=float((order[:, :20] == truth_loc[:, None]).any(1).mean() * 100),
            post_R100=float((order[:, :100] == truth_loc[:, None]).any(1).mean() * 100),
            unique=int(len(np.unique(pred_ids70))),
            row_entropy_P=float((-(P70 * np.log(np.maximum(P70, 1e-30))).sum(1)).mean()),
            mean_OCF_wrong=float(S[pred_ids70[wrong], truth_ids[wrong]].mean()) if wrong.any() else 100.0,
            hybrid_S=float(S[pred_ids70, truth_ids].mean()),
        )
        r = check2[m]["exp70_cached"]
        log(
            f"T3 {m} {'exp70_cached':28s} postT1={r['post_T1']:5.1f} postR20={r['post_R20']:5.1f} "
            f"postR100={r['post_R100']:5.1f} uniq={r['unique']} H={r['row_entropy_P']:.2f} "
            f"wrongOCF={r['mean_OCF_wrong']:.2f} hS={r['hybrid_S']:.3f}"
        )

    print(
        f"{'arm':28s} | {'preT1':>6s} {'postT1':>6s} {'postR20':>7s} {'postR100':>8s} "
        f"{'uniq':>6s} {'H_P':>6s} {'wrong':>6s} {'hS':>7s}",
        flush=True,
    )
    for arm in (
        "exp70_cached",
        "Base_KRR_9U_rel_quad",
        "Base_KRR_9U_rel_bilinear",
        "EXP112_9U_quad",
        "EXP112_9U_bilinear",
    ):
        rows = [check2[m][arm] for m in MICE]

        def avg(k):
            vals = [rows[0].get(k, float("nan")), rows[1].get(k, float("nan"))]
            return float(np.nanmean(vals))

        print(
            f"{arm:28s} | {avg('pre_T1'):6.1f} {avg('post_T1'):6.1f} {avg('post_R20'):7.1f} "
            f"{avg('post_R100'):8.1f} {avg('unique'):6.0f} {avg('row_entropy_P'):6.2f} "
            f"{avg('mean_OCF_wrong'):6.2f} {avg('hybrid_S'):7.3f}",
            flush=True,
        )

    # Harness-bug gate
    exp112_t2_bilin = 0.5 * (
        check1["mice1"]["EXP112_9U_bilinear"]["hybrid_S"]
        + check1["mice2"]["EXP112_9U_bilinear"]["hybrid_S"]
    )
    exp112_t3_bilin = 0.5 * (
        check2["mice1"]["EXP112_9U_bilinear"]["hybrid_S"]
        + check2["mice2"]["EXP112_9U_bilinear"]["hybrid_S"]
    )
    d_t2 = exp112_t2_bilin - EXP112_REP["T2_hybrid_mean"]
    d_t3 = exp112_t3_bilin - EXP112_REP["T3_hybrid_mean"]
    harness = (d_t2 >= 3.0) or (d_t3 >= 3.0)
    log(f"bilinΔ vs EXP112-reported: T2 {exp112_t2_bilin:.3f} ({d_t2:+.3f}) T3 {exp112_t3_bilin:.3f} ({d_t3:+.3f})")

    png = None
    if harness:
        from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
        from siclink.paths import load_paths

        log("HARNESS jump ≥+3.0 — one-shot Exact PNG on EXP112_bilinear…")
        root = load_paths().official
        if not (root / "catalog.json").exists():
            root = ROOT / "data/official_dataset"
        img = np.load(root / "train/pictures.npz")["images"]
        pix = ((img >= 128) * 255).astype(np.uint8)
        memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo_exp112.npz")
        # T2 bilin preds
        png = {}
        for m in MICE:
            pred = check1[m]["EXP112_9U_bilinear"]["pred"]
            sc = np.asarray(eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=1), np.float64)
            png[f"T2_{m}"] = float(sc.mean())
        png["T2_mean"] = 0.5 * (png["T2_mice1"] + png["T2_mice2"])
        log(f"one-shot PNG T2 bilin mean={png['T2_mean']:.3f}")
        memo.save()
    else:
        log("No ≥+3.0 hybrid jump — skip Exact PNG")

    # Also compare bilin vs quad within same decode
    t2_quad = 0.5 * (check1["mice1"]["EXP112_9U_quad"]["hybrid_S"] + check1["mice2"]["EXP112_9U_quad"]["hybrid_S"])
    t2_t21 = 0.5 * (check1["mice1"]["T2_1_cached"]["hybrid_S"] + check1["mice2"]["T2_1_cached"]["hybrid_S"])
    t3_quad = 0.5 * (check2["mice1"]["EXP112_9U_quad"]["hybrid_S"] + check2["mice2"]["EXP112_9U_quad"]["hybrid_S"])
    t3_70 = 0.5 * (check2["mice1"]["exp70_cached"]["hybrid_S"] + check2["mice2"]["exp70_cached"]["hybrid_S"])

    # Verdict: harness only if bilin under fixed decoder jumps +3 vs reported EXP112 hybrid
    # OR if bilin closes most of gap to T2_1 while retrieval already higher
    if harness:
        verdict = "HARNESS_BUG_CONFIRMED"
    else:
        verdict = "REAL_MODEL_GAP_PROCEED_EXP113"

    print(f"\nVERDICT = {verdict}", flush=True)
    print(
        f"  T2: T2_1={t2_t21:.3f} EXP112_quad={t2_quad:.3f} EXP112_bilin={exp112_t2_bilin:.3f} "
        f"(Δbilin_vs_reported={d_t2:+.3f})",
        flush=True,
    )
    print(
        f"  T3: exp70={t3_70:.3f} EXP112_quad={t3_quad:.3f} EXP112_bilin={exp112_t3_bilin:.3f} "
        f"(Δbilin_vs_reported={d_t3:+.3f})",
        flush=True,
    )

    report = dict(
        experiment="EXP112B_SWAP_CHECK",
        ALLOW_KAGGLE_SUBMIT=False,
        check1_T2=clean(check1),
        check2_T3=clean(check2),
        deltas=dict(
            exp112_t2_bilin=exp112_t2_bilin,
            exp112_t3_bilin=exp112_t3_bilin,
            d_t2_vs_reported=d_t2,
            d_t3_vs_reported=d_t3,
            t2_quad=t2_quad,
            t2_t21=t2_t21,
            t3_quad=t3_quad,
            t3_70=t3_70,
        ),
        one_shot_png=png,
        verdict=verdict,
        wall=time.time() - t0,
    )
    out = OUT / "REPORT_exp112b_swap.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\n=== STOP wall={report['wall']:.1f}s wrote {out} ALLOW_KAGGLE_SUBMIT=False ===", flush=True)


if __name__ == "__main__":
    main()
