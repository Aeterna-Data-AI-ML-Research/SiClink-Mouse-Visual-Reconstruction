"""FAB-20 (CPU): margin / disagreement-gated CNN fusion (FAB-15 motivated), R4 nested read."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"

OUT = Path("fab/runs/fab20_margin_gate")
ALPHA, TAU = 1.5, (0.12, 0.12)
GATE = dict(delta=0.30, z=2.5)


def ship_fuse_picks(c, fd, sh, Lf, mi):
    ps = (c.posterior(sh, TAU[mi]) @ fd["U"].T).argmax(1)
    pf = (c.posterior(Lf, TAU[mi]) @ fd["U"].T).argmax(1)
    return ps, pf


def logits_disagree_only(sh, cnn, c, fd, mi):
    Lf = B.fuse(sh, cnn, ALPHA)
    ps, pf = ship_fuse_picks(c, fd, sh, Lf, mi)
    L = np.array(sh, dtype=np.float64, copy=True)
    L[ps != pf] = Lf[ps != pf]
    return L


def logits_m2_disagree(sh, cnn, c, fd, mi):
    Lf = B.fuse(sh, cnn, ALPHA)
    if mi == 0:
        return B.fuse(sh, cnn, ALPHA)
    ps, pf = ship_fuse_picks(c, fd, sh, Lf, mi)
    L = np.array(sh, dtype=np.float64, copy=True)
    L[ps != pf] = Lf[ps != pf]
    return L


def logits_m1_disagree_m2_fuse(sh, cnn, c, fd, mi):
    Lf = B.fuse(sh, cnn, ALPHA)
    if mi == 1:
        return Lf
    ps, pf = ship_fuse_picks(c, fd, sh, Lf, mi)
    L = np.array(sh, dtype=np.float64, copy=True)
    L[ps != pf] = Lf[ps != pf]
    return L


def logits_m2_margin_gate(sh, cnn, mi):
    from scripts.exp32_expected_ocf import posterior

    p = posterior(sh, TAU[mi])
    gap = np.sort(p, 1)[:, -1] - np.sort(p, 1)[:, -2]
    g = np.clip(gap / np.maximum(np.median(gap), 1e-9), 0.0, 1.0)[:, None]
    if mi == 0:
        return B.fuse(sh, cnn, ALPHA)
    return sh + (ALPHA * g) * B.rowz(cnn) * sh.std(1, keepdims=True)


def logits_m2_only_disagree(sh, cnn, c, fd, mi):
    Lf = B.fuse(sh, cnn, ALPHA)
    if mi == 0:
        return sh.astype(np.float64, copy=False)
    ps, pf = ship_fuse_picks(c, fd, sh, Lf, mi)
    L = np.array(sh, dtype=np.float64, copy=True)
    L[ps != pf] = Lf[ps != pf]
    return L


VARIANTS = dict(
    disagree_only=logits_disagree_only,
    m1_disagree_m2_fuse=logits_m1_disagree_m2_fuse,
    m2_disagree_only=logits_m2_only_disagree,
    m2_margin_gate=logits_m2_margin_gate,
)


def glyph_vectors():
    store = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        sc = B.Scorer(c, fd, f)
        arms = {k: [] for k in ("baseline", *VARIANTS)}
        try:
            for mi, m in enumerate(B.MICE):
                cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
                for s in range(4):
                    sh = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                    Lb = B.fuse(sh, cnn[s], ALPHA)
                    arms["baseline"].append(np.asarray(
                        c.exact([(c.posterior(Lb, TAU[mi]) @ fd["U"].T).argmax(1)],
                                np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float).ravel())
                    for name, fn in VARIANTS.items():
                        if name == "m2_margin_gate":
                            L = fn(sh, cnn[s], mi)
                        else:
                            L = fn(sh, cnn[s], c, fd, mi)
                        pick = (c.posterior(L, TAU[mi]) @ fd["U"].T).argmax(1)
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
        for name in VARIANTS:
            z = paired_sample_bootstrap_z(store[read][name], g0, seed=920 + read)
            reads[f"f{pick}->f{read}/{name}"] = dict(
                baseline=float(g0.mean()), variant=float(store[read][name].mean()),
                delta=z["delta_mean"], z=z["z"])
            verdict[name] = verdict.get(name, True) and (z["delta_mean"] >= GATE["delta"] and z["z"] >= GATE["z"])
    report = dict(reads=reads, gate=GATE, pass_any=any(verdict.values()), per_variant_pass=verdict, submitted=False)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    stage_all()