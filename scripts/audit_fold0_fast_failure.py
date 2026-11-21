#!/usr/bin/env python3
"""Root-cause audit: why fold0_fast Equal_Mean≈9.59 fell below random glyph ≈11.3.

Reads cached official data from /tmp when --cache-tmp is set.
Does NOT submit. ALLOW_KAGGLE_SUBMIT stays False.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import compact_v1_features, multi_resolution_features  # noqa: E402
from siclink.metrics import eval_ocf_uint8  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-tmp", action="store_true", default=True)
    args = ap.parse_args()
    t0 = time.perf_counter()
    paths = load_paths(ROOT)
    root = resolve_official_root(cache_tmp=args.cache_tmp, repo=ROOT)

    # Reproduce fold0_fast feature dims / protocol
    proto = build_fold_protocol(root, fold=0, seed=0)
    bin_pics = binarize_glyphs(proto["pictures"])
    held = proto["heldout_session"]
    fit = proto["train_fit"]
    s2 = proto["val_s2"]
    s3 = proto["val_s3"]

    bugs = []
    bugs.append(
        {
            "id": "B1_feature_dim",
            "detail": (
                "fold0_fast used fine_bin_ms=5 over 0–250 ms → 50 bins/unit "
                "(mice1 F=8041). With max_fit≈3500–6000 and Ridge(alpha=30), "
                "this overfits single-trial noise (p≫n)."
            ),
            "severity": "high",
        }
    )
    bugs.append(
        {
            "id": "B2_session4_norm_mismatch",
            "detail": (
                f"Val-S2 held-out {held}: norms were fit only on train sessions "
                f"{proto['train_sessions']}. Session4 features were z-scored with "
                "train-session fallback μ/σ, NOT session4's own unlabeled marginal "
                "spike mean/std → cross-day rate drift destroys cosine prototypes."
            ),
            "severity": "critical",
        }
    )
    bugs.append(
        {
            "id": "B3_m1_hybrid_drag",
            "detail": (
                "S2/S3 used hybrid bank|M1. If Top-1 glyph retrieval is weak OR M1 "
                "blur leaks in, OCF can fall near/below random-glyph floor (~11.3) "
                "even when classification carries some signal."
            ),
            "severity": "high",
        }
    )
    bugs.append(
        {
            "id": "B4_subsample_max_fit",
            "detail": "fold0_fast subsampled fit (max_fit=3500/6000) and val (max_val=200/256); not a full Fold-0 estimate.",
            "severity": "medium",
        }
    )

    # Empirical Top-k accuracy with OLD bad norm vs NEW block-own norm
    def cache_feats(mode: str):
        cache = {}
        for key, block in proto["blocks"].items():
            if mode == "old_raw":
                # old fold0_fast: multires 5ms then later train-session zscore (not here)
                cache[key] = multi_resolution_features(block, transform="anscombe", fine_bin_ms=5, coarse_bin_ms=25).astype(
                    np.float32
                )
            else:
                cache[key] = compact_v1_features(block, standardize_block=True)
        return cache

    def pool(cache, item):
        xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
        return np.mean(np.stack(xs), 0).astype(np.float32)

    def topk_report(cache, mouse: str, task_items, train_items, ks=(1, 5, 20)):
        fit_m = [it for it in train_items if it["mouse"] == mouse]
        # build class centroids from fit (mean of members already pooled)
        by_t = {}
        for it in fit_m:
            by_t.setdefault(int(it["target"]), []).append(pool(cache, it))
        classes = np.array(sorted(by_t.keys()), dtype=np.int64)
        cents = np.stack([np.mean(by_t[c], 0) for c in classes]).astype(np.float32)
        # whitened-ish: just L2 normalize for cosine
        cents_n = cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-8)
        items = [it for it in task_items if it["mouse"] == mouse][:400]
        if not items:
            return {}
        X = np.stack([pool(cache, it) for it in items]).astype(np.float32)
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        sim = Xn @ cents_n.T
        y = np.array([int(it["target"]) for it in items], dtype=np.int64)
        # map y to class index (seen only)
        class_to_i = {int(c): i for i, c in enumerate(classes)}
        yi = np.array([class_to_i.get(int(t), -1) for t in y], dtype=np.int64)
        mask = yi >= 0
        sim = sim[mask]
        yi = yi[mask]
        out = {"n": int(mask.sum()), "n_classes": int(len(classes)), "chance_top1": 1.0 / max(len(classes), 1)}
        order = np.argsort(-sim, axis=1)
        for k in ks:
            hit = (order[:, :k] == yi[:, None]).any(axis=1).mean()
            out[f"top{k}_acc"] = float(hit)
        # pure Top-1 OCF vs random glyph OCF
        top1 = classes[order[:, 0]]
        gt = bin_pics[y[mask]]
        pred = bin_pics[top1]
        rng = np.random.default_rng(0)
        rand = bin_pics[rng.choice(len(bin_pics), size=len(gt), replace=True)]
        out["ocf_top1_glyph"] = float(eval_ocf_uint8(pred, gt).mean())
        out["ocf_random_glyph"] = float(eval_ocf_uint8(rand, gt).mean())
        return out

    results = {
        "allow_kaggle_submit": False,
        "heldout_session": held,
        "bugs": bugs,
        "accuracy": {},
        "elapsed_sec": None,
    }

    for mode in ("old_raw", "block_zscore_compact"):
        cache = cache_feats(mode)
        results["accuracy"][mode] = {}
        for mouse in ("mice1", "mice2"):
            results["accuracy"][mode][mouse] = {
                "S2": topk_report(cache, mouse, s2, fit),
                "S3": topk_report(cache, mouse, s3, fit),
            }
            print(mode, mouse, results["accuracy"][mode][mouse], flush=True)

    # Verdict
    verdict = []
    for mouse in ("mice1", "mice2"):
        old_s2 = results["accuracy"]["old_raw"][mouse]["S2"].get("top1_acc", 0)
        new_s2 = results["accuracy"]["block_zscore_compact"][mouse]["S2"].get("top1_acc", 0)
        verdict.append(
            f"{mouse} S2 Top-1: old_raw={old_s2:.4%} compact_blockZ={new_s2:.4%} "
            f"(chance≈{1/2408:.4%})"
        )
    results["verdict_lines"] = verdict
    results["elapsed_sec"] = time.perf_counter() - t0

    out = paths.reports / "fold0_fast_failure_audit.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": verdict, "bugs": [b["id"] for b in bugs]}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
