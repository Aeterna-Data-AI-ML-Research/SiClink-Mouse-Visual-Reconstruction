"""FAB-24 (CPU): CNN evidence temperature t on render CNN before fuse; α=1.5, τ=0.12/0.12."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"

OUT = Path("fab/runs/fab24_cnn_temp")
ALPHA, TAU = 1.5, (0.12, 0.12)
TEMPS = (0.5, 0.75, 1.0, 1.25, 2.0)
GATE = dict(delta=0.30, z=2.5)


def fuse_cnn_temp(sh, cnn, alpha, temp):
    """Temperature on the CNN evidence term (post row-z). Pre-multiply cnn by t is row-z invariant."""
    rz = B.rowz(cnn)
    return sh + alpha * float(temp) * rz * sh.std(1, keepdims=True)


def vectors():
    store = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        sc = B.Scorer(c, fd, f)
        arms = {k: [] for k in ("baseline", *[f"t{t}" for t in TEMPS])}
        try:
            for mi, m in enumerate(B.MICE):
                cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
                for s in range(4):
                    sh = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                    Lb = B.fuse(sh, cnn[s], ALPHA)
                    arms["baseline"].append(np.asarray(
                        c.exact([(c.posterior(Lb, TAU[mi]) @ fd["U"].T).argmax(1)],
                                np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float).ravel())
                    for t in TEMPS:
                        Lt = fuse_cnn_temp(sh, cnn[s], ALPHA, t) if t != 1.0 else Lb
                        pick = (c.posterior(Lt, TAU[mi]) @ fd["U"].T).argmax(1)
                        arms[f"t{t}"].append(np.asarray(
                            c.exact([pick], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float).ravel())
            store[f] = {k: np.concatenate(v) for k, v in arms.items()}
        finally:
            sc.close()
    return store


def stage_all():
    from siclink.paired_gate import paired_sample_bootstrap_z

    OUT.mkdir(parents=True, exist_ok=True)
    store = vectors()
    reads, verdict = {}, {}
    for pick, read in ((4, 5), (5, 4)):
        g0 = store[read]["baseline"]
        for t in TEMPS:
            name = f"t{t}"
            z = paired_sample_bootstrap_z(store[read][name], g0, seed=924 + read + int(t * 10))
            reads[f"f{pick}->f{read}/{name}"] = dict(
                baseline=float(g0.mean()), variant=float(store[read][name].mean()),
                delta=z["delta_mean"], z=z["z"], cnn_temp=t)
            verdict[name] = verdict.get(name, True) and (z["delta_mean"] >= GATE["delta"] and z["z"] >= GATE["z"])
    report = dict(
        reads=reads, gate=GATE, alpha=ALPHA, tau=TAU, temps=TEMPS,
        note="effective_alpha=1.5*t on row-z CNN term; cnn*t before row-z is invariant",
        pass_any=any(verdict.values()), per_variant_pass=verdict, submitted=False)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    stage_all()