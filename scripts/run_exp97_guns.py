#!/usr/bin/env python3
"""EXP97_SMOKING_GUNS_V2 — Part A forensics flush, then Part B repaired Bet3 + whitened RCCA."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["OMP_NUM_THREADS"] = "1"

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp97_guns"
CACHE = ROOT / ".cache_tmp/exp97_guns"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}|e97] {m}", flush=True)


def main():
    t0 = time.time()
    root = load_paths().official
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")

    # ─── PART A ───
    from siclink.exp97_guns.part_a import run_check1, run_check2

    c1 = run_check1(root, entries, img, pix)
    c2 = run_check2(root, entries)
    part_a = dict(
        experiment="EXP97_SMOKING_GUNS_V2",
        part="A",
        wall_s=round(time.time() - t0, 2),
        check1=c1,
        check2=c2,
        ALLOW_KAGGLE_SUBMIT=False,
    )
    (OUT / "partA_forensics.json").write_text(json.dumps(part_a, indent=2, default=float))
    log(f"FLUSHED partA_forensics.json wall={part_a['wall_s']}s")

    # ─── PART B ───
    from siclink.exp97_guns.part_b import run_check3, run_check4

    c3 = run_check3(root, entries, img, pix)
    c4 = run_check4(root, entries, img, pix, c3)

    # Breakthrough scan
    breakthroughs = []
    if c3.get("em") and c3["em"].get("kept"):
        breakthroughs.append(("check3_em", c3["em"].get("delta_mean", 0)))
    for row in c4.get("rows", []):
        if abs(row.get("delta_mean", 0) or 0) >= 0.50:
            breakthroughs.append((row["arm"], row["delta_mean"]))

    report = dict(
        experiment="EXP97_SMOKING_GUNS_V2",
        ALLOW_KAGGLE_SUBMIT=False,
        wall_s=round(time.time() - t0, 2),
        partA=part_a,
        check3=c3,
        check4=c4,
        breakthroughs=breakthroughs,
        pre_midnight=dict(
            live_lb=46.94093,
            T2_1=33.330,
            T2_1_lb_lift=0.405,
            any_ge_0_50_ocf=bool(breakthroughs),
            action="STACK_CANDIDATE" if breakthroughs else "NO_STACK_TONIGHT",
        ),
    )
    (OUT / "REPORT_exp97.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"wrote REPORT_exp97.json wall={report['wall_s']}s")

    # ─── PRINT TABLES ───
    print("\n=== CHECK1 T1 SNR / BANK ===")
    for m, r in c1["per_mouse"].items():
        hits = (c1.get("bank_coverage") or {}).get("outside_340_bank_hits") or {}
        print(
            f"{m} | r_split B_R16 med={r['r_split_B_R16']['median']:.3f} vs pub={r['r_split_pub_R20']['median']:.3f} | "
            f"agree 8v8={r['agree_B_R16_8v8']:.3f} vs 10v10={r['agree_pub_10v10']:.3f} | "
            f"med_maxP CV={r['med_maxP_B_R16']:.3f} vs pub={r['med_maxP_pub_R20']:.3f} | "
            f"outside_hits={hits.get(m)}"
        )
    print("cand_origin:", c1["cand_origin"][:180])
    print("bank_gap:", c1["bank_coverage"].get("gap", "")[:160])

    print("\n=== CHECK2 CHRONO ===")
    for key in sorted(c2["splits"]):
        if not (key.startswith("test/task3") or key.startswith("test/task2") or key.endswith("session1")):
            continue
        s = c2["splits"][key]
        print(
            f"{key} | lag1={s['lag1_total']:.4f} | lag5={s['lag5_total']:.4f} | "
            f"lag25={s['lag25_total']:.4f} | lag100={s['lag100_total']:.4f} | "
            f"shuffled?={c2['summary']['test_task3_shuffled'] if 'task3' in key else 'n/a'} | "
            f"detrend={c2['T3_detrend'].get('status')}"
        )
    print(
        f"SUMMARY test3_shuffled={c2['summary']['test_task3_shuffled']} "
        f"max_t3={c2['summary']['max_lag1_5_test_task3']:.4f} max_train={c2['summary']['max_lag1_5_train']:.4f} "
        f"T3_detrend={c2['T3_detrend']}"
    )

    print("\n=== CHECK3 REPAIRED BET3 ===")
    print(
        f"bug={c3.get('bug_cause')} | oracle m1/m2/mean={c3.get('oracle')} | "
        f"nonchronic_R100={c3.get('nonchronic_R100')} | EM={c3.get('em')}"
    )

    print("\n=== CHECK4 WHITENED DISC ===")
    for row in c4.get("rows", []):
        print(
            f"{row['task']} | {row['arm']} | R100 m1={row.get('m1_R100')} m2={row.get('m2_R100')} | "
            f"corr_DC={row.get('corr_DC')} | fused m1/m2/mean={row.get('fused_m1')}/{row.get('fused_m2')}/{row.get('fused_mean')} "
            f"(Δ={row.get('delta_mean')}, z={row.get('z')})"
        )

    print("\n=== PRE-MIDNIGHT ===")
    print(json.dumps(report["pre_midnight"], indent=2))
    print("STOP ALLOW_KAGGLE_SUBMIT=False")


if __name__ == "__main__":
    main()
