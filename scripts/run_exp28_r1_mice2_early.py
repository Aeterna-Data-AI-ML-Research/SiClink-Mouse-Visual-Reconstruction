#!/usr/bin/env python3
"""Exp28 Phase-1 R1: mice2 early-latency windows (atomic vs baseline).

Lever: WINDOWS_MICE2_EARLY for mice2 only; mice1 unchanged.
Eval: CV-T2 + CV-T3, both folds, both mice (mice1 = regression check).
Decision metric: hybrid assigned-pair OCF (not S_OCF_340).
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

from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.cv_harness import cv_t2_slot, cv_t3_slot, load_hybrid_S
from siclink.exp28_krr_assign.features import build_kernels
from siclink.exp28_krr_assign.assets import load_CG
from siclink.exp28_krr_assign.windows import WINDOWS_BASELINE, WINDOWS_MICE2_EARLY
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.paired_gate import paired_sample_bootstrap_z

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
LEDGER = OUT / "EXPERIMENT_LEDGER.jsonl"


def load_D(windows_by_mouse: dict[str, list]):
    root = resolve_official_root()
    cat = json.loads((root / "catalog.json").read_text())
    D = {}
    for e in cat["blocks"]:
        key = (e["split"] if e["split"] == "train" else e["task"], e["mouse"], e["session"])
        wins = windows_by_mouse[e["mouse"]]
        D[key] = load_block(root / e["path"], int(e["n_units"]), windows=wins)
    pics = np.load(root / "train" / "pictures.npz")["images"]
    GT = (pics >= 128).astype(np.float32)
    CG, _ = load_CG()
    return D, GT, CG


def run_arm(name: str, windows_by_mouse: dict):
    t0 = time.time()
    D, GT, CG = load_D(windows_by_mouse)
    # Kernels depend only on glyphs
    kern = build_kernels(GT, CG, lam=1.0)
    S = load_hybrid_S()
    rows = []
    for fold in (0, 1):
        for mouse in ("mice1", "mice2"):
            r2 = cv_t2_slot(D, mouse, fold, kern, S)
            r3 = cv_t3_slot(D, mouse, fold, kern, S)
            rows.append({k: v for k, v in r2.items() if k not in ("scores", "pred")})
            rows.append({k: v for k, v in r3.items() if k != "scores"})
            # keep scores for paired z on T2
            rows[-2]["_scores_t2"] = r2["scores"]
            rows[-1]["_scores_t3"] = r3["scores"]
    return {"name": name, "seconds": time.time() - t0, "rows": rows}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("[R1] baseline arm", flush=True)
    base = run_arm(
        "baseline",
        {"mice1": WINDOWS_BASELINE, "mice2": WINDOWS_BASELINE},
    )
    print("[R1] early mice2 arm", flush=True)
    cand = run_arm(
        "R1_mice2_early",
        {"mice1": WINDOWS_BASELINE, "mice2": WINDOWS_MICE2_EARLY},
    )

    # Compare per slot
    def index(rows):
        return {(r["slot"], r["fold"]): r for r in rows}

    Ib, Ic = index(base["rows"]), index(cand["rows"])
    results = []
    for slot in ("T2/mice1", "T2/mice2", "T3/mice1", "T3/mice2"):
        for fold in (0, 1):
            b, c = Ib[(slot, fold)], Ic[(slot, fold)]
            key = "_scores_t2" if slot.startswith("T2") else "_scores_t3"
            z = paired_sample_bootstrap_z(c[key], b[key], n_boot=500, seed=28 + fold)
            results.append(
                {
                    "lever_id": "R1_mice2_early",
                    "slot": slot,
                    "fold": fold,
                    "ocf_base": b["ocf"],
                    "ocf_cand": c["ocf"],
                    "delta": c["ocf"] - b["ocf"],
                    "top1_base": b.get("top1"),
                    "top1_cand": c.get("top1"),
                    "top20_base": b.get("top20"),
                    "top20_cand": c.get("top20"),
                    "paired_z": float(z["z"]),
                    "ci95": z["ci95"],
                }
            )
            print(
                f"{slot} f{fold}: base={b['ocf']:.3f} cand={c['ocf']:.3f} Δ={c['ocf']-b['ocf']:+.3f} z={z['z']:.2f}",
                flush=True,
            )

    # Promotion: both folds improve and z>=2.5 on that slot
    verdicts = {}
    for slot in ("T2/mice1", "T2/mice2", "T3/mice1", "T3/mice2"):
        f0 = next(r for r in results if r["slot"] == slot and r["fold"] == 0)
        f1 = next(r for r in results if r["slot"] == slot and r["fold"] == 1)
        keep = f0["delta"] > 0 and f1["delta"] > 0 and min(f0["paired_z"], f1["paired_z"]) >= 2.5
        # for mice1 expect ~0 change
        verdicts[slot] = "KEEP" if keep else "KILL"
        # ledger lines
        for r in (f0, f1):
            entry = {
                **r,
                "ocf_f0": f0["ocf_cand"],
                "ocf_f1": f1["ocf_cand"],
                "ocf_2fold": 0.5 * (f0["ocf_cand"] + f1["ocf_cand"]),
                "verdict": verdicts[slot],
                "mechanism": "mice2 early-latency 20ms-start multi-window; mice1 baseline windows",
            }
            with LEDGER.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

    out = {
        "lever_id": "R1_mice2_early",
        "verdicts": verdicts,
        "results": [{k: v for k, v in r.items()} for r in results],
        "seconds_base": base["seconds"],
        "seconds_cand": cand["seconds"],
    }
    (OUT / "R1_mice2_early.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"verdicts": verdicts}, indent=2))


if __name__ == "__main__":
    main()
