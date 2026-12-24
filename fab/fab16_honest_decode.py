"""FAB-16 (CPU): fold-honest deployable decoders vs FAB-07 baseline (R4, per session).

Variants: EU mix (shipped+fused), per-row tau scale, posterior argmax vs forest MBR.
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

OUT = Path("fab/runs/fab16_decode")
ALPHA, TAU = 1.5, (0.12, 0.12)
GATE = dict(delta=0.30, z=2.5)


def decode_rowspread(L, c, fd, mi):
    """Per-row logit scaling before the same global Sinkhorn (deployable)."""
    med = np.median(L.std(1))
    scales = np.clip(med / np.maximum(L.std(1), 1e-8), 0.65, 1.35)
    Ls = L / scales[:, None]
    return (c.posterior(Ls, TAU[mi]) @ fd["U"].T).argmax(1)


def decode_mix(c, fd, ship, fused, mi, w):
    ps = c.posterior(ship, TAU[mi]) @ fd["U"].T
    pf = c.posterior(fused, TAU[mi]) @ fd["U"].T
    return ((1 - w) * ps + w * pf).argmax(1)


def glyph_vectors():
    store = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        sc = B.Scorer(c, fd, f)
        arms = {k: [] for k in ("baseline", "p_argmax", "eu_mix_85", "row_spread")}
        try:
            for mi, m in enumerate(B.MICE):
                cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
                for s in range(4):
                    sh = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                    Lf = B.fuse(sh, cnn[s], ALPHA)
                    specs = (
                        ("baseline", (c.posterior(Lf, TAU[mi]) @ fd["U"].T).argmax(1)),
                        ("p_argmax", c.posterior(Lf, TAU[mi]).argmax(1)),
                        ("eu_mix_85", decode_mix(c, fd, sh, Lf, mi, 0.85)),
                        ("row_spread", decode_rowspread(Lf, c, fd, mi)),
                    )
                    for name, pick in specs:
                        arms[name].append(np.asarray(
                            c.exact([pick], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float).ravel())
            store[f] = {k: np.concatenate(v) for k, v in arms.items()}
        finally:
            sc.close()
    return store


def stage_all():
    from siclink.paired_gate import paired_sample_bootstrap_z
    OUT.mkdir(parents=True, exist_ok=True)
    store = glyph_vectors()
    reads, verdict = {}, {}
    for pick, read in ((4, 5), (5, 4)):
        g0 = store[read]["baseline"]
        for name in ("p_argmax", "eu_mix_85", "row_spread"):
            z = paired_sample_bootstrap_z(store[read][name], g0, seed=916 + read)
            reads[f"f{pick}->f{read}/{name}"] = dict(
                baseline=float(g0.mean()), variant=float(store[read][name].mean()),
                delta=z["delta_mean"], z=z["z"])
            verdict[name] = verdict.get(name, True) and (z["delta_mean"] >= GATE["delta"] and z["z"] >= GATE["z"])
    report = dict(reads=reads, gate=GATE, pass_any=any(verdict.values()), per_variant_pass=verdict, submitted=False)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    stage_all()