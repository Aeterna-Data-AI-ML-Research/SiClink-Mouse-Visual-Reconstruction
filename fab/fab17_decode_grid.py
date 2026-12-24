"""FAB-17 (CPU): extra deployable decoders from FAB-15/16 hints (R4, per session)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"
assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"

OUT = Path("fab/runs/fab17_decode")
ALPHA, TAU = 1.5, (0.12, 0.12)
GATE = dict(delta=0.30, z=2.5)


def decode_mix(c, fd, ship, fused, mi, w):
    ps = c.posterior(ship, TAU[mi]) @ fd["U"].T
    pf = c.posterior(fused, TAU[mi]) @ fd["U"].T
    return ((1 - w) * ps + w * pf).argmax(1)


def fuse_logits(sh, cnn, mi):
    if mi == 0:
        return sh.astype(np.float64, copy=False)
    return B.fuse(sh, cnn, ALPHA)


def glyph_vectors():
    store = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        sc = B.Scorer(c, fd, f)
        arms = {k: [] for k in ("baseline", "mice2_fused_only", "eu_mix_95", "eu_mix_70")}
        try:
            for mi, m in enumerate(B.MICE):
                cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
                for s in range(4):
                    sh = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                    Lf_full = B.fuse(sh, cnn[s], ALPHA)
                    Lf_m2 = fuse_logits(sh, cnn[s], mi)
                    base = (c.posterior(Lf_full, TAU[mi]) @ fd["U"].T).argmax(1)
                    specs = (
                        ("baseline", base),
                        ("mice2_fused_only", (c.posterior(Lf_m2, TAU[mi]) @ fd["U"].T).argmax(1)),
                        ("eu_mix_95", decode_mix(c, fd, sh, Lf_full, mi, 0.95)),
                        ("eu_mix_70", decode_mix(c, fd, sh, Lf_full, mi, 0.70)),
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
        for name in ("mice2_fused_only", "eu_mix_95", "eu_mix_70"):
            z = paired_sample_bootstrap_z(store[read][name], g0, seed=917 + read)
            reads[f"f{pick}->f{read}/{name}"] = dict(
                baseline=float(g0.mean()), variant=float(store[read][name].mean()),
                delta=z["delta_mean"], z=z["z"])
            verdict[name] = verdict.get(name, True) and (z["delta_mean"] >= GATE["delta"] and z["z"] >= GATE["z"])
    report = dict(reads=reads, gate=GATE, pass_any=any(verdict.values()), per_variant_pass=verdict, submitted=False)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    stage_all()