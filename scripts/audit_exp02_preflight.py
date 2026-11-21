#!/usr/bin/env python3
"""Phase 1 pre-flight: what exp02 package used + RankGauss train-session vs block-marginal."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.metrics import equal_mean, eval_ocf_uint8  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, ensure_volume_tmpdir, load_paths, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    block_normalize,
    embed_whitened,
    fit_whitened_centroids,
    multiscale_v2_features,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False


def main():
    ensure_volume_tmpdir()
    paths = load_paths(ROOT)
    t0 = time.perf_counter()

    print("=" * 72)
    print("PRE-FLIGHT: submissions/exp02_inductive package identity")
    print("=" * 72)
    dry = json.loads((paths.root / "submissions" / "exp02_inductive" / "dry_run_report.json").read_text())
    print(json.dumps(dry, indent=2))
    print(
        "\nINTERPRETATION:\n"
        "  dry_run pipeline tag = exp02_hybrid_mbr_exp00+MBR_pack\n"
        "  → packaged with whitened prototypes fit on ALL train sessions + ALL glyphs\n"
        "    (classes=2748 in dry-run log), NOT Fold-0 2408-seen exp02_rankgauss CV weights.\n"
        "  exp02_rankgauss Fold-0 CV (20.54) used session4 holdout + 2408 closed-set gallery.\n"
    )

    m = json.loads((paths.runs / "exp02" / "official" / "fold0" / "metrics.json").read_text())
    print("=" * 72)
    print("exp02_rankgauss Fold-0 CV diagnostics")
    print("=" * 72)
    pipe = m["pipelines"]["exp02_rankgauss"]
    print(f"MACRO S1={pipe['S1']:.4f} S2={pipe['S2']:.4f} S3={pipe['S3']:.4f} EM={pipe['equal_mean']:.4f}")
    print(f"CI95={pipe['bootstrap']['ci95']}")
    print(f"S1_n/S2_n/S3_n from hybrid raw lens ≈ 680 / 800 / 800 (OCF capped in exp02 script)")
    pm = m["per_mouse"]["rankgauss"]
    acc = m["accuracy"]["rankgauss"]
    for mouse in ("mice1", "mice2"):
        print(f"\n{mouse}:")
        print(f"  OCF S1={pm[mouse]['S1']:.2f} S2={pm[mouse]['S2']:.2f} S3={pm[mouse]['S3']:.2f} EM={pm[mouse]['equal_mean']:.2f}")
        for t in ("S2", "S3"):
            a = acc[mouse][t]
            print(
                f"  {t} Top1/5/20={a['top1_acc']:.4%}/{a['top5_acc']:.4%}/{a['top20_acc']:.4%} n={a['n']}"
            )

    print("\n" + "=" * 72)
    print("Strictly inductive Rank-Gauss: train[mouse,session] vs block-marginal")
    print("=" * 72)
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    proto = build_fold_protocol(root, fold=0, seed=0)
    bin_pics = binarize_glyphs(proto["pictures"])
    # Build raw features per block (no norm yet)
    raw = {k: multiscale_v2_features(b) for k, b in proto["blocks"].items()}

    def rg_fit_transform(train_x, test_x):
        """Fit rank-gauss on train_x columns, apply same ranking map approx via combined ranks.
        Practical: fit by stacking train only for ppf reference via empirical CDF of train."""
        from scipy.stats import norm

        n_tr, f = train_x.shape
        out = np.empty_like(test_x, dtype=np.float32)
        for j in range(f):
            col_tr = np.sort(train_x[:, j])
            # empirical CDF of test against train
            ranks = np.searchsorted(col_tr, test_x[:, j], side="left").astype(np.float64)
            p = (ranks + 0.5) / max(n_tr, 1)
            p = np.clip(p, 1e-6, 1 - 1e-6)
            out[:, j] = norm.ppf(p)
        return out

    # Compare on Val-S3 (same-session inductive) + Val-S1 (multi-session pool)
    results = {"allow_kaggle_submit": False, "modes": {}}
    ocf_memo = {}

    def ocf_ids(pred, gt):
        sc = []
        for p, g in zip(pred.tolist(), gt.tolist()):
            key = (int(p), int(g))
            if key not in ocf_memo:
                ocf_memo[key] = float(eval_ocf_uint8(bin_pics[p][None], bin_pics[g][None], device="cpu")[0])
            sc.append(ocf_memo[key])
        return float(np.mean(sc))

    for mode_name, use_train_session in (("train_session_rg", True), ("block_marginal_rg", False)):
        # Per mouse: build normalized caches
        caches = {}
        for key, block in proto["blocks"].items():
            if use_train_session:
                # For train blocks: rankgauss on full block (unlabeled marginal of train session)
                caches[key] = rank_gauss_block(raw[key])
            else:
                caches[key] = rank_gauss_block(raw[key])
        # Both modes identical for pure train-block cache; difference is Val transform:
        # train_session: for a val item, transform features using fit on OTHER samples in same block
        # block_marginal: use the block's full RG including the val sample (mild leakage for S3)

        scores = {"S1": [], "S2": [], "S3": []}
        for mouse in ("mice1", "mice2"):
            fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
            # build X from members with chosen norm
            def feat_item(it, leave_out=False):
                xs = []
                for m in it["members"]:
                    x = raw[m.block_key][m.sample_index]
                    if use_train_session and leave_out:
                        # LOO-ish: RG from other samples in block
                        others = np.delete(raw[m.block_key], m.sample_index, axis=0)
                        x = rg_fit_transform(others, x[None])[0]
                    else:
                        x = caches[m.block_key][m.sample_index]
                    xs.append(x)
                return np.mean(np.stack(xs), 0).astype(np.float32)

            Xtr = np.stack([feat_item(it, leave_out=False) for it in fit])
            ytr = np.array([int(it["target"]) for it in fit], dtype=np.int64)
            st = fit_whitened_centroids(Xtr, ytr, pca_dim=256)

            for tname, items_all, max_n in (
                ("S1", proto["val_s1"], 340),
                ("S2", proto["val_s2"], 400),
                ("S3", proto["val_s3"], 400),
            ):
                items = [it for it in items_all if it["mouse"] == mouse]
                rng = np.random.default_rng(0 if mouse == "mice1" else 1)
                if len(items) > max_n:
                    idx = rng.choice(len(items), max_n, replace=False)
                    items = [items[i] for i in idx]
                X = np.stack([feat_item(it, leave_out=(tname in ("S1", "S3") and use_train_session)) for it in items])
                y = np.array([int(it["target"]) for it in items], dtype=np.int64)
                Z = embed_whitened(st, X)
                if tname == "S1":
                    # open-set: nearest seen centroid → bank glyph
                    sim = Z @ st["centroids_n"].T
                    pred = st["classes"][sim.argmax(1)]
                else:
                    sim = Z @ st["centroids_n"].T
                    pred = st["classes"][sim.argmax(1)]
                sc = ocf_ids(pred, y)
                scores[tname].append(sc)
                print(f"  {mode_name} {mouse} {tname} OCF={sc:.2f} n={len(items)}", flush=True)

        em = equal_mean(float(np.mean(scores["S1"])), float(np.mean(scores["S2"])), float(np.mean(scores["S3"])))
        results["modes"][mode_name] = {
            "S1": float(np.mean(scores["S1"])),
            "S2": float(np.mean(scores["S2"])),
            "S3": float(np.mean(scores["S3"])),
            "equal_mean": em,
        }
        print(f"{mode_name} EM={em:.3f}", flush=True)

    winner = max(results["modes"], key=lambda k: results["modes"][k]["equal_mean"])
    results["winner"] = winner
    results["elapsed_sec"] = time.perf_counter() - t0
    out = paths.runs / "exp03_inductive" / "preflight_exp02_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwinner RankGauss mode={winner}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
