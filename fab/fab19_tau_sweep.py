"""FAB-19 (CPU): uniform τ sweep on fused R4 decode (deployable), cross-fold read."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"

OUT = Path("fab/runs/fab19_tau")
ALPHA = 1.5
TAUS = (0.10, 0.11, 0.13, 0.14)
BASE = (0.12, 0.12)
GATE = dict(delta=0.30, z=2.5)


def vectors(tau_pair):
    store = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        sc = B.Scorer(c, fd, f)
        chunks = []
        try:
            for mi, m in enumerate(B.MICE):
                cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
                for s in range(4):
                    sh = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                    Lf = B.fuse(sh, cnn[s], ALPHA)
                    pick = (c.posterior(Lf, tau_pair[mi]) @ fd["U"].T).argmax(1)
                    chunks.append(np.asarray(
                        c.exact([pick], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float).ravel())
            store[f] = np.concatenate(chunks)
        finally:
            sc.close()
    return store


def stage_all():
    from siclink.paired_gate import paired_sample_bootstrap_z

    OUT.mkdir(parents=True, exist_ok=True)
    base = vectors(BASE)
    reads, verdict = {}, {}
    for t in TAUS:
        tau = (t, t)
        name = f"tau_{t:.2f}"
        var = vectors(tau)
        for pick, read in ((4, 5), (5, 4)):
            z = paired_sample_bootstrap_z(var[read], base[read], seed=919 + read + int(t * 100))
            reads[f"f{pick}->f{read}/{name}"] = dict(
                baseline=float(base[read].mean()), variant=float(var[read].mean()),
                delta=z["delta_mean"], z=z["z"], tau=tau)
        verdict[name] = all(
            reads[f"f{pick}->f{read}/{name}"]["delta"] >= GATE["delta"] and reads[f"f{pick}->f{read}/{name}"]["z"] >= GATE["z"]
            for pick, read in ((4, 5), (5, 4)))
    report = dict(reads=reads, gate=GATE, baseline_tau=BASE, pass_any=any(verdict.values()), per_variant_pass=verdict, submitted=False)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    stage_all()