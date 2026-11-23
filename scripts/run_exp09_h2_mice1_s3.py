#!/usr/bin/env python3
"""Leak-fixed H2 S3, FULL Val-S3, mice1 only — per-mouse splice candidate.

ALLOW_KAGGLE_SUBMIT=False.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
os.environ.update(MPLBACKEND="Agg", COPYFILE_DISABLE="1", PYTORCH_ENABLE_MPS_FALLBACK="1",
                  FULL_FOLD="1", PYTHONUNBUFFERED="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
assert ALLOW_KAGGLE_SUBMIT is False
from siclink.autoresearch.champion import FLOORS, load_champion
from siclink.autoresearch.closed_set_cv import (
    CACHE, pick_device, run_fold_head,
)
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo
from siclink.postprocess import binarize_glyphs
from siclink.whitened_features import contour_pca_targets

OUT = ROOT / "runs" / "exp09_h2_mice1"
OUT.mkdir(parents=True, exist_ok=True)

def log(m):
    line=f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    (OUT/"run.log").open("a").write(line+"\n")

def paired_z(new, old, spread):
    return (new-old)/max(spread/1.41421356237, 1e-3)

def main():
    cfg = {"session_alpha": 0.35, "tau": 0.75, "beta": 0.0, "only_tasks": ["S3"],
           "top_m": 32, "full_fold": True, "huber": True}
    # also try alpha=0.5 as second cfg if first fails
    configs = [
        {"name": "a035", **cfg},
        {"name": "a050", **{**cfg, "session_alpha": 0.5, "tau": 0.5, "beta": 0.25}},
    ]
    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    S = np.load(CACHE / "S_soft_iou.npz")["S"].astype(np.float32)
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    G = len(bin_pics)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = v
    np.fill_diagonal(S, 100.0)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    champ = load_champion()
    slot_old = float((champ.get("slots") or {}).get("S3/mice1", {}).get("ocf_2fold") or FLOORS["S3"])
    results = []
    for c in configs:
        name = c.pop("name")
        log(f"=== H2 mice1 S3 cfg={name} {c} ===")
        folds = {}
        for fold in (0, 1):
            # monkey: only score mice1 by filtering after — run_fold_head does both mice.
            # To save time, patch only_tasks and accept mice2 cost OR duplicate lighter path.
            out = run_fold_head(
                fold=fold, head="H2_S3_InSession_Shrinkage", device=device,
                bin_pics=bin_pics, S=S, memo=memo, targets_emb=targets, epochs=8, cfg=c,
            )
            folds[f"fold{fold}"] = out["per_mouse"]["mice1/S3"]
            log(f"fold{fold} mice1 OCF={folds[f'fold{fold}']['ocf']:.3f} n={folds[f'fold{fold}']['n']}")
            # also log mice2 for completeness
            if "mice2/S3" in out["per_mouse"]:
                m2 = out["per_mouse"]["mice2/S3"]
                log(f"fold{fold} mice2 OCF={m2['ocf']:.3f} n={m2['n']}")
        f0, f1 = float(folds["fold0"]["ocf"]), float(folds["fold1"]["ocf"])
        mean = 0.5 * (f0 + f1)
        delta = mean - slot_old
        z = paired_z(mean, slot_old, abs(f0 - f1))
        ff0, ff1 = FLOORS["fold0"]["S3"], FLOORS["fold1"]["S3"]
        ok = delta >= 0.30 and z >= 2.0 and f0 >= ff0 - 0.15 and f1 >= ff1 - 0.15
        row = {"name": name, "cfg": c, "fold0": f0, "fold1": f1, "mean": mean,
               "old": slot_old, "delta": delta, "z": z, "pass_splice_mice1": ok}
        results.append(row)
        log(f"{name} mean={mean:.3f} Δ={delta:+.3f} z={z:.2f} pass={ok}")
        if ok:
            log("SPLICE_OK mice1/S3")
            break
    memo.save()
    out = {"results": results, "allow_kaggle_submit": False}
    (OUT/"summary.json").write_text(json.dumps(out, indent=2))
    return 0 if any(r["pass_splice_mice1"] for r in results) else 2

if __name__ == "__main__":
    raise SystemExit(main())
