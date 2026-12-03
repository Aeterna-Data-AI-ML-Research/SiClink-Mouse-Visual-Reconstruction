#!/usr/bin/env python
"""EXP100_LEAK_AND_SCALE_AUDIT — local CPU only, crash on missing files."""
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

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np

from scripts.exp32_expected_ocf import posterior
from siclink.exp99_gm.score import std_match
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

CACHE = ROOT / ".cache_tmp/exp100_sttwin5"
OUT = ROOT / "runs/exp100_sttwin5"
MICE = ("mice1", "mice2")
FOLD_HELD = {0: "session4", 1: "session3", 2: "session2", 3: "session1"}


def must(p: Path):
    if not p.exists():
        raise FileNotFoundError(f"MISSING: {p}")
    return p


def corr_dc(A, B):
    A = np.asarray(A, np.float64).ravel()
    B = np.asarray(B, np.float64).ravel()
    A, B = A - A.mean(), B - B.mean()
    return float((A @ B) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12))


def row_std_med(L):
    return float(np.median(np.asarray(L, np.float64).std(1)))


def top1_r100(L):
    G = len(L)
    order = np.argsort(-np.asarray(L), 1)
    top1 = float((order[:, 0] == np.arange(G)).mean())
    r100 = float((order[:, :100] == np.arange(G)[:, None]).any(1).mean())
    return top1, r100


def rz(L):
    """Row-z: center + unit row-std (scale-preserved convex blend helper)."""
    L = np.asarray(L, np.float64)
    m = L.mean(1, keepdims=True)
    s = np.maximum(L.std(1, keepdims=True), 1e-6)
    return ((L - m) / s).astype(np.float32)


def decode(L, ids, pix, util, memo, tau):
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred = ids[(P @ util.T).argmax(1)]
    order = np.argsort(-np.asarray(L), 1)
    G = len(L)
    top1 = float((order[:, 0] == np.arange(G)).mean())
    r100 = float((order[:, :100] == np.arange(G)[:, None]).any(1).mean())
    sc = np.asarray(eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=8), np.float64)
    return dict(ocf=float(sc.mean()), top1=top1, r_at_100=r100, scores=sc)


def mean4(cells):
    """cells: list of (m1,m2) → mean_4f, m1_mean, m2_mean"""
    m1 = [c[0] for c in cells]
    m2 = [c[1] for c in cells]
    fold_means = [0.5 * (a + b) for a, b in cells]
    return float(np.mean(fold_means)), float(np.mean(m1)), float(np.mean(m2))


def main():
    t0 = time.time()
    must(CACHE)
    pic_p = must(ROOT / "data/official_dataset/train/pictures.npz")
    pairs_p = must(ROOT / "runs/exp76_supervised_match/t2_pairs0.npz")
    for f in range(4):
        must(CACHE / f"t2_oof_f{f}.npz")
        must(ROOT / "runs/exp40_expected_utility" / f"utility_f{f}.npy")

    img = np.load(pic_p)["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)

    oof = {}
    for f in range(4):
        z = np.load(must(CACHE / f"t2_oof_f{f}.npz"))
        for k in (
            "L_base_mice1",
            "L_base_mice2",
            "L_m_mice1",
            "L_m_mice2",
            "L_p_mice1",
            "L_p_mice2",
            "ids",
        ):
            if k not in z.files:
                raise KeyError(f"t2_oof_f{f}.npz missing key {k}")
        oof[f] = {
            "ids": z["ids"].astype(np.int64),
            "L_base": {m: z[f"L_base_{m}"].astype(np.float32) for m in MICE},
            "L_m": {m: z[f"L_m_{m}"].astype(np.float32) for m in MICE},
            "L_p": {m: z[f"L_p_{m}"].astype(np.float32) for m in MICE},
            "util": np.asarray(np.load(ROOT / "runs/exp40_expected_utility" / f"utility_f{f}.npy", mmap_mode="r")),
        }
        memo = ExactPairOCFMemo(pairs_p)
        gmemo_p = ROOT / ".cache_tmp/exact_pair_ocf_memo.npz"
        if gmemo_p.exists():
            g = ExactPairOCFMemo(gmemo_p)
            for (i, j), v in g._dict.items():
                if memo.get(i, j) is None:
                    memo.set(i, j, v)
        memo.path = CACHE / f"png_t2_f{f}_audit.npz"
        oof[f]["memo"] = memo
        # share one growing dict across folds for fewer cold misses
        if f > 0:
            oof[f]["memo"]._dict.update(oof[0]["memo"]._dict)

    print("=== PART1 train sessions (from folds.py FOLD_HELD + runner) ===")
    for f in range(4):
        held = FOLD_HELD[f]
        train = [f"session{i}" for i in range(1, 5) if f"session{i}" != held]
        print(f"  fold{f}: train={train} heldout={held}")

    # ── Part2.1 raw stats ──
    print("\n=== PART2.1 Raw stats (all 4 folds × 2 mice pooled as 8 cells; also per-fold) ===")
    print("fold mouse | med_rowstd Lb/Lm/Lp | top1% Lb/Lm/Lp | R@100 Lb/Lm/Lp | corr(Lm,Lb) corr(Lp,Lb) corr(Lm,Lp)")
    stats_rows = []
    for f in range(4):
        for m in MICE:
            Lb, Lm, Lp = oof[f]["L_base"][m], oof[f]["L_m"][m], oof[f]["L_p"][m]
            t1b, r1b = top1_r100(Lb)
            t1m, r1m = top1_r100(Lm)
            t1p, r1p = top1_r100(Lp)
            row = dict(
                fold=f,
                mouse=m,
                med_std_Lb=row_std_med(Lb),
                med_std_Lm=row_std_med(Lm),
                med_std_Lp=row_std_med(Lp),
                top1_Lb=t1b,
                top1_Lm=t1m,
                top1_Lp=t1p,
                r100_Lb=r1b,
                r100_Lm=r1m,
                r100_Lp=r1p,
                c_Lm_Lb=corr_dc(Lm, Lb),
                c_Lp_Lb=corr_dc(Lp, Lb),
                c_Lm_Lp=corr_dc(Lm, Lp),
            )
            stats_rows.append(row)
            print(
                f"f{f} {m} | {row['med_std_Lb']:.3g}/{row['med_std_Lm']:.3g}/{row['med_std_Lp']:.3g} | "
                f"{100*t1b:.2f}/{100*t1m:.2f}/{100*t1p:.2f} | "
                f"{100*r1b:.1f}/{100*r1m:.1f}/{100*r1p:.1f} | "
                f"{row['c_Lm_Lb']:+.4f} {row['c_Lp_Lb']:+.4f} {row['c_Lm_Lp']:+.4f}"
            )

    def agg(key):
        return float(np.mean([r[key] for r in stats_rows]))

    print(
        f"MEAN8 | med_std {agg('med_std_Lb'):.3g}/{agg('med_std_Lm'):.3g}/{agg('med_std_Lp'):.3g} | "
        f"top1% {100*agg('top1_Lb'):.2f}/{100*agg('top1_Lm'):.2f}/{100*agg('top1_Lp'):.2f} | "
        f"R@100 {100*agg('r100_Lb'):.1f}/{100*agg('r100_Lm'):.1f}/{100*agg('r100_Lp'):.1f} | "
        f"corr {agg('c_Lm_Lb'):+.4f} {agg('c_Lp_Lb'):+.4f} {agg('c_Lm_Lp'):+.4f}"
    )

    # ── Part2.2 scale-normalized standalone Exact PNG OCF ──
    print("\n=== PART2.2 Scale-Normalized Standalone Exact PNG OCF ===")

    def run_arm(name, L_fn, taus):
        out = {}
        for tau in taus:
            cells = []
            for f in range(4):
                m1m2 = []
                for m in MICE:
                    L = L_fn(oof[f], m)
                    sc = decode(L, oof[f]["ids"], pix, oof[f]["util"], oof[f]["memo"], tau)
                    m1m2.append(sc["ocf"])
                    print(f"  {name} τ={tau} f{f} {m}={sc['ocf']:.3f}", flush=True)
                cells.append(tuple(m1m2))
            mean_4f, m1, m2 = mean4(cells)
            out[tau] = dict(mean_4f=mean_4f, m1=m1, m2=m2, cells=cells)
            print(f"  >> {name} τ={tau}: 4f={mean_4f:.3f} m1={m1:.3f} m2={m2:.3f}", flush=True)
        return out

    arms = {}
    arms["T2_1_Lbase"] = run_arm(
        "T2_1",
        lambda b, m: b["L_base"][m],
        (0.17, 0.14, 0.10, 0.08),
    )
    arms["Lm_stdmatch"] = run_arm(
        "Lm_sm",
        lambda b, m: std_match(b["L_m"][m], b["L_base"][m]),
        (0.17, 0.14),
    )
    arms["Lp_stdmatch"] = run_arm(
        "Lp_sm",
        lambda b, m: std_match(b["L_p"][m], b["L_base"][m]),
        (0.17, 0.14),
    )
    arms["Lm_plus_Lp_stdmatch"] = run_arm(
        "Lm+Lp_sm",
        lambda b, m: (
            std_match(b["L_m"][m], b["L_base"][m]) + std_match(b["L_p"][m], b["L_base"][m])
        ).astype(np.float32),
        (0.14,),
    )

    # ── Part2.3 boundary check LOFO-nested ──
    # Use REPORT LOFO a1 (per fold/mouse), a2=0.30 (boundary), sweep τ
    # Compare: (A) raw L_base + a1*Lm + a2*Lp  (NO std_match)
    #          (B) convex (1-w1-w2)*rz(Lb)+w1*rz(Lm)+w2*rz(Lp) with w1,w2 from a1,a2 renormalized
    #          (C) EXP100 formula: Lb + a1*std_match(Lm,Lb) + a2*std_match(Lp,Lb)
    print("\n=== PART2.3 Boundary Check (LOFO a1 from REPORT, a2=0.30 fixed; τ sweep) ===")
    rep_p = must(OUT / "REPORT_exp100_sttwin5.json")
    rep = json.loads(rep_p.read_text())
    lofo_a = rep["step1"]["lofo_alphas"]

    taus_b = (0.06, 0.08, 0.10, 0.12, 0.14, 0.17)
    boundary = {"raw_unnorm": {}, "convex_rz": {}, "exp100_stdmatch": {}}
    for kind in boundary:
        for tau in taus_b:
            cells = []
            for f in range(4):
                m1m2 = []
                for m in MICE:
                    a1, a2, tau_rep, _ = lofo_a[f"{f}_{m}"]
                    a1, a2 = float(a1), float(a2)
                    assert abs(a2 - 0.30) < 1e-9, (f, m, a2)
                    Lb, Lm, Lp = oof[f]["L_base"][m], oof[f]["L_m"][m], oof[f]["L_p"][m]
                    if kind == "raw_unnorm":
                        Lf = (Lb + a1 * Lm + a2 * Lp).astype(np.float32)
                    elif kind == "convex_rz":
                        # map a1,a2 → simplex weights; residual on base
                        s = 1.0 + a1 + a2
                        w1, w2 = a1 / s, a2 / s
                        w0 = 1.0 - w1 - w2
                        Lf = (w0 * rz(Lb) + w1 * rz(Lm) + w2 * rz(Lp)).astype(np.float32)
                    else:
                        Lf = (
                            Lb + a1 * std_match(Lm, Lb) + a2 * std_match(Lp, Lb)
                        ).astype(np.float32)
                    sc = decode(Lf, oof[f]["ids"], pix, oof[f]["util"], oof[f]["memo"], tau)
                    m1m2.append(sc["ocf"])
                    print(f"  {kind} τ={tau} f{f} {m} a1={a1} ocf={sc['ocf']:.3f}", flush=True)
                cells.append(tuple(m1m2))
            mean_4f, m1, m2 = mean4(cells)
            boundary[kind][tau] = dict(mean_4f=mean_4f, m1=m1, m2=m2)
            print(f"  >> {kind} τ={tau}: 4f={mean_4f:.3f} m1={m1:.3f} m2={m2:.3f}", flush=True)

    # Compact tables
    print("\n======== STANDALONE / LOFO BREAKDOWN TABLE ========")
    print("--- Raw stats MEAN8 ---")
    print(
        f"med_row_std Lb/Lm/Lp = {agg('med_std_Lb'):.4g}/{agg('med_std_Lm'):.4g}/{agg('med_std_Lp'):.4g}"
    )
    print(
        f"standalone Top-1% Lb/Lm/Lp = {100*agg('top1_Lb'):.2f}/{100*agg('top1_Lm'):.2f}/{100*agg('top1_Lp'):.2f}"
    )
    print(
        f"standalone R@100% Lb/Lm/Lp = {100*agg('r100_Lb'):.2f}/{100*agg('r100_Lm'):.2f}/{100*agg('r100_Lp'):.2f}"
    )
    print(
        f"corr_DC(Lm,Lb)/(Lp,Lb)/(Lm,Lp) = {agg('c_Lm_Lb'):+.4f}/{agg('c_Lp_Lb'):+.4f}/{agg('c_Lm_Lp'):+.4f}"
    )

    print("\n--- Exact PNG OCF 4-fold mean (m1/m2) ---")
    for name, d in arms.items():
        for tau, v in d.items():
            print(f"{name} τ={tau}: {v['mean_4f']:.3f} ({v['m1']:.3f}/{v['m2']:.3f})")

    print("\n--- Boundary τ-sweep (LOFO a1, a2=0.30) 4f (m1/m2) ---")
    print(f"{'τ':>5} | {'raw_unnorm':>22} | {'convex_rz':>22} | {'exp100_stdmatch':>22}")
    for tau in taus_b:
        cells = []
        for kind in ("raw_unnorm", "convex_rz", "exp100_stdmatch"):
            v = boundary[kind][tau]
            cells.append(f"{v['mean_4f']:.3f} ({v['m1']:.2f}/{v['m2']:.2f})")
        print(f"{tau:5.2f} | {cells[0]:>22} | {cells[1]:>22} | {cells[2]:>22}")

    payload = dict(
        stats_rows=stats_rows,
        arms={k: {str(t): {kk: vv for kk, vv in v.items() if kk != "cells"} for t, v in d.items()} for k, d in arms.items()},
        boundary=boundary,
        elapsed=time.time() - t0,
    )
    # cells are tuples — make JSON safe
    for k, d in arms.items():
        for t, v in d.items():
            payload["arms"][k][str(t)]["cells"] = [[float(a), float(b)] for a, b in v["cells"]]
    (OUT / "AUDIT_exp100_leak_scale.json").write_text(json.dumps(payload, indent=2))
    print(f"\nALLOW_KAGGLE_SUBMIT=False STOP  elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
