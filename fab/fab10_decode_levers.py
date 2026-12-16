"""FAB-10 (CPU only): decode levers for fused Task 1 — not CNN-alone, not gray expected-OCF, no banned caches.

Baseline = FAB-07 (fused render CNN, alpha 1.5, tau 0.12/0.12, one session of 4 trials per decode).

    python -B -m fab.fab10_decode_levers all
    FAB_FOLD=4 python -B -m fab.fab10_decode_levers fold
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"
assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"

OUT = Path("fab/runs/fab10_levers")
ALPHA = 1.5
TAU_BASE = (0.12, 0.12)
TAU_ASYM = (0.16, 0.12)
ALPHAS = (1.25, 1.75)


def _glyph(sc, c, fd, mi, evidence, tau_pair):
    t = tau_pair[mi]
    picks = [(c.posterior(x, t) @ fd["U"].T).argmax(1) for x in evidence]
    s = np.asarray(c.exact(picks, np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float)
    return s.reshape(len(evidence), 340).mean(0)


def eval_fold():
    assert B.FOLD in B.OUTER_FOLDS
    c, fd, _ = B.shipped(B.FOLD)
    sc = B.Scorer(c, fd, B.FOLD)
    variants = {}
    try:
        for mi, m in enumerate(B.MICE):
            cnn = np.load(B.OUT / f"cnn_render_f{B.FOLD}_{m}.npy")
            blocks = [B.fuse(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[s], ALPHA) for s in range(4)]
            pooled = [np.mean(blocks, 0)]
            variants[f"{m}/baseline"] = _glyph(sc, c, fd, mi, blocks, TAU_BASE)
            variants[f"{m}/tau_asym"] = _glyph(sc, c, fd, mi, blocks, TAU_ASYM)
            variants[f"{m}/logit_pool"] = _glyph(sc, c, fd, mi, pooled, TAU_BASE)
            for a in ALPHAS:
                bl = [B.fuse(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[s], a) for s in range(4)]
                variants[f"{m}/alpha_{a}"] = _glyph(sc, c, fd, mi, bl, TAU_BASE)
        mean = {k: float(v.mean()) for k, v in variants.items()}
        B.log(f"f{B.FOLD} baseline {mean['mice1/baseline']:.3f}/{mean['mice2/baseline']:.3f} | "
              f"asym {mean['mice1/tau_asym']:.3f}/{mean['mice2/tau_asym']:.3f} | "
              f"pool {mean['mice1/logit_pool']:.3f}/{mean['mice2/logit_pool']:.3f}")
        return dict(fold=B.FOLD, mean=mean, glyphs=variants)
    finally:
        sc.close()


def stage_fold():
    OUT.mkdir(parents=True, exist_ok=True)
    r = eval_fold()
    (OUT / f"fold_f{B.FOLD}.json").write_text(json.dumps(dict(fold=r["fold"], mean=r["mean"]), indent=1))
    np.savez_compressed(OUT / f"glyphs_f{B.FOLD}.npz", **r["glyphs"])


def stage_all():
    from siclink.paired_gate import paired_sample_bootstrap_z
    OUT.mkdir(parents=True, exist_ok=True)
    glyphs = {}
    means = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        r = eval_fold()
        means[f] = r["mean"]
        np.savez_compressed(OUT / f"glyphs_f{f}.npz", **r["glyphs"])
        glyphs[f] = r["glyphs"]
    reads = {}
    for pick, read in ((4, 5), (5, 4)):
        g0 = np.concatenate([glyphs[read][f"{m}/baseline"] for m in B.MICE])
        for suffix in ("tau_asym", "logit_pool", "alpha_1.25", "alpha_1.75"):
            g1 = np.concatenate([glyphs[read][f"{m}/{suffix}"] for m in B.MICE])
            z = paired_sample_bootstrap_z(g1, g0, seed=410 + pick * 10 + read)
            reads[f"f{pick}->f{read}/{suffix}"] = dict(baseline=float(g0.mean()), variant=float(g1.mean()),
                                                       delta=z["delta_mean"], z=z["z"])
    (OUT / "REPORT.json").write_text(json.dumps(dict(means=means, cross_read=reads, submitted=False), indent=1))
    print(json.dumps(reads, indent=1), flush=True)


if __name__ == "__main__":
    globals()[f"stage_{sys.argv[1]}"]()