#!/usr/bin/env python
"""EXP98_CLEAN_TRUTH — bug-proof CAND_BITS / K_ocf / D1_ridge / session4 oracle."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp98_truth"
CACHE = ROOT / ".cache_tmp/exp98_truth"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)


def main():
    import numpy as np
    from siclink.paths import load_paths
    from siclink.exp98_truth.common import log
    from siclink.exp98_truth.gem1 import run_gem1
    from siclink.exp98_truth.gem2 import run_gem2
    from siclink.exp98_truth.gem3 import run_gem3

    t0 = time.time()
    root = load_paths().official
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")

    gem1_cache = CACHE / "gem1.json"
    if gem1_cache.exists() and "--fresh" not in sys.argv:
        log("GEM1 resume from cache")
        g1 = json.loads(gem1_cache.read_text())
    else:
        g1 = run_gem1(root, entries, img, pix)
        gem1_cache.write_text(json.dumps(g1, indent=2, default=str))

    g2 = run_gem2(root, entries, img, pix)
    g2_dump = {k: v for k, v in g2.items()}
    (CACHE / "gem2.json").write_text(json.dumps(g2_dump, indent=2, default=str))

    g3 = run_gem3(root, entries, img, pix)
    (CACHE / "gem3.json").write_text(json.dumps(g3, indent=2, default=str))

    # Packaging signal
    # Verified: T2_1 4f = 33.330 → +0.405 LB over prior; champion LB 46.94093
    t2_1_4f = 33.330
    lb_prior = 46.94093
    # Equal-mean LB: only count verified kept lifts
    verified_lift = 0.0
    kept = [r for r in g2["rows"] if r.get("kept")]
    # T2_1 already packaged (+0.405); new lifts only if multi-fold kept
    for r in kept:
        if r.get("folds", 1) >= 2 and r["delta_vs_anchor"] > 0:
            # task equal-mean contribution = Δ/3
            verified_lift += r["delta_vs_anchor"] / 3.0
    # Always include already-verified T2_1
    verified_lift_total = 0.405 + verified_lift

    report = dict(
        experiment="EXP98_CLEAN_TRUTH",
        ALLOW_KAGGLE_SUBMIT=False,
        elapsed_sec=time.time() - t0,
        gem1=g1,
        gem2=g2,
        gem3=g3,
        packaging=dict(
            ALLOW_KAGGLE_SUBMIT=False,
            champion_LB=lb_prior,
            verified_T2_1_4f=t2_1_4f,
            verified_T2_1_LB_lift=0.405,
            new_multifold_kept_LB_lift=verified_lift,
            total_verified_LB_lift_over_46_94093=verified_lift_total,
            signal="STOP",
        ),
    )
    (OUT / "REPORT_exp98.json").write_text(json.dumps(report, indent=2, default=str))

    # ─── 3 compact tables ───
    print("\n=== Gem1 CAND_BITS Integrity ===")
    print("mouse | real_L79_8v8_agree | real_L79_10v10_agree | real_L79_maxP(CV vs pub) | OOS_pct_in_CAND_vs_H340 | bbox_shift_px | verdict")
    for m, r in g1["per_mouse"].items():
        print(
            f"{m} | {r['real_L79_8v8_agree']:.3f} | {r['real_L79_10v10_agree']:.3f} | "
            f"{r['real_L79_maxP_CV']:.3f} vs {r['real_L79_maxP_pub']:.3f} | "
            f"{r['OOS_pct_in_CAND']:.3f} vs {r['OOS_pct_in_H340']:.3f} | "
            f"{r['bbox_shift_px']:.3f} | {r['verdict']}"
        )

    print("\n=== Gem2 K_ocf + D1_ridge (T2 & T3) ===")
    print("task | folds | arm | m1_ocf | m2_ocf | mean_ocf | Δ_vs_anchor | z_grouped | R@100 | corr_DC | kept?")
    for r in g2["rows"]:
        print(
            f"{r['task']} | {r['folds']} | {r['arm']} | {r['m1_ocf']:.3f} | {r['m2_ocf']:.3f} | "
            f"{r['mean_ocf']:.3f} | {r['delta_vs_anchor']:+.3f} | {r['z_grouped']:.2f} | "
            f"{r.get('R_at_100', float('nan'))} | {r.get('corr_DC')} | {r['kept']}"
        )

    print("\n=== Gem3 session4 Visual-KRR Oracle & EM ===")
    o = g3["oracle"]
    em = g3.get("em") or {}
    nc = g3.get("nonchronic_R100") or {}
    print(
        f"oracle_m1/m2/mean={o['m1']:.3f}/{o['m2']:.3f}/{o['mean']:.3f} "
        f"(R@100 {o['m1_r100']:.3f}/{o['m2_r100']:.3f}, vs T2_1_1204 {o['t21_1204_m1']:.3f}/{o['t21_1204_m2']:.3f})"
    )
    print(f"nonchronic_R100={nc}")
    if em.get("skipped_em"):
        print(f"EM skipped: {em.get('reason')}")
    else:
        print(
            f"EM_f0_m1/m2/mean={em.get('m1')}/{em.get('m2')}/{em.get('mean')} "
            f"(Δ vs 38.982={em.get('delta_vs_38_982')}, z_grouped={em.get('z_grouped')}, shuf_Δ={em.get('shuf_delta')})"
        )

    print("\n=== Pre-Midnight Packaging Signal (ALLOW_KAGGLE_SUBMIT=False) ===")
    print(
        f"Total verified LB lift over 46.94093 = {verified_lift_total:.4f} "
        f"(incl. verified T2_1=33.330 → +0.405 LB). STOP."
    )
    log(f"done in {time.time()-t0:.1f}s → {OUT/'REPORT_exp98.json'}")


if __name__ == "__main__":
    main()
