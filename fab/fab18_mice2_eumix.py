"""FAB-18 (CPU): EU mix only on mice2 (FAB-15 churn driver), R4 deployable."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"

OUT = Path("fab/runs/fab18_mice2_mix")
ALPHA, TAU = 1.5, (0.12, 0.12)
GATE = dict(delta=0.30, z=2.5)
WS = (0.90, 0.95, 0.98)


def pick(c, fd, sh, Lf, mi, w_fused):
    ps = c.posterior(sh, TAU[mi]) @ fd["U"].T
    pf = c.posterior(Lf, TAU[mi]) @ fd["U"].T
    if mi == 1 and w_fused < 1.0:
        return ((1 - w_fused) * ps + w_fused * pf).argmax(1)
    return pf.argmax(1)


def glyph_vectors():
    store = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        sc = B.Scorer(c, fd, f)
        names = ["baseline"] + [f"m2_mix_{int(w * 100)}" for w in WS]
        arms = {k: [] for k in names}
        try:
            for mi, m in enumerate(B.MICE):
                cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
                for s in range(4):
                    sh = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                    Lf = B.fuse(sh, cnn[s], ALPHA)
                    arms["baseline"].append(np.asarray(
                        c.exact([pick(c, fd, sh, Lf, mi, 1.0)], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool),
                        float).ravel())
                    for w, label in zip(WS, names[1:]):
                        arms[label].append(np.asarray(
                            c.exact([pick(c, fd, sh, Lf, mi, w)], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool),
                            float).ravel())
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
        for name in store[read]:
            if name == "baseline":
                continue
            z = paired_sample_bootstrap_z(store[read][name], g0, seed=918 + read)
            reads[f"f{pick}->f{read}/{name}"] = dict(
                baseline=float(g0.mean()), variant=float(store[read][name].mean()),
                delta=z["delta_mean"], z=z["z"])
            verdict[name] = verdict.get(name, True) and (z["delta_mean"] >= GATE["delta"] and z["z"] >= GATE["z"])
    report = dict(reads=reads, gate=GATE, pass_any=any(verdict.values()), per_variant_pass=verdict, submitted=False)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    stage_all()