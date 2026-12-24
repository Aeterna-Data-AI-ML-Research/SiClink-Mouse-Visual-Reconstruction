"""FAB-23 (CPU): on ship≠fuse EU picks, take fuse only if EU_fused >= EU_shipped (else ship)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"

OUT = Path("fab/runs/fab23_disagree_guard")
ALPHA, TAU = 1.5, (0.12, 0.12)
GATE = dict(delta=0.30, z=2.5)


def pick_guard(c, fd, sh, Lf, mi, *, m2_only: bool):
    eu_s = c.posterior(sh, TAU[mi]) @ fd["U"].T
    eu_f = c.posterior(Lf, TAU[mi]) @ fd["U"].T
    ps, pf = eu_s.argmax(1), eu_f.argmax(1)
    pick = pf.copy()
    disagree = ps != pf
    if m2_only and mi == 0:
        return pf
    guard = disagree & (np.max(eu_s, 1) > np.max(eu_f, 1))
    pick[guard] = ps[guard]
    return pick


def vectors():
    store = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        sc = B.Scorer(c, fd, f)
        arms = {k: [] for k in ("baseline", "disagree_guard", "m2_disagree_guard")}
        try:
            for mi, m in enumerate(B.MICE):
                cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
                for s in range(4):
                    sh = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                    Lf = B.fuse(sh, cnn[s], ALPHA)
                    picks = (
                        ("baseline", (c.posterior(Lf, TAU[mi]) @ fd["U"].T).argmax(1)),
                        ("disagree_guard", pick_guard(c, fd, sh, Lf, mi, m2_only=False)),
                        ("m2_disagree_guard", pick_guard(c, fd, sh, Lf, mi, m2_only=True)),
                    )
                    for name, pick in picks:
                        arms[name].append(np.asarray(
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
        for name in ("disagree_guard", "m2_disagree_guard"):
            z = paired_sample_bootstrap_z(store[read][name], g0, seed=923 + read)
            reads[f"f{pick}->f{read}/{name}"] = dict(
                baseline=float(g0.mean()), variant=float(store[read][name].mean()),
                delta=z["delta_mean"], z=z["z"])
            verdict[name] = verdict.get(name, True) and (z["delta_mean"] >= GATE["delta"] and z["z"] >= GATE["z"])
    report = dict(reads=reads, gate=GATE, pass_any=any(verdict.values()), per_variant_pass=verdict, submitted=False)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    stage_all()