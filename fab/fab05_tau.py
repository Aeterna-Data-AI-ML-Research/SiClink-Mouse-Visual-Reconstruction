"""FAB-05: posterior temperature of the fused Task 1 scorer (shipped + 1.5 x CNN, render input).

The shipped temperatures (0.16 mice1, 0.12 mice2) were set for the shipped evidence alone. This scans the
temperature for the shipped and the fused evidence in the two fold regimes that bracket the public blocks
(20 trials of one session): one session of 4 trials, and the four sessions pooled (16 trials).
Exact official OCF. One fold picks, the other fold reads.

    FAB_FOLD=4 python -B -m fab.fab05_tau scan
    FAB_FOLD=5 python -B -m fab.fab05_tau scan
    python -B -m fab.fab05_tau read
"""
from __future__ import annotations

import json
import sys

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

OUT = B.OUT.parent / "fab05_tau"
TAUS = (0.03, 0.05, 0.08, 0.12, 0.16, 0.22, 0.30)
ALPHA = 1.5


def stage_scan():
    assert B.FOLD in B.OUTER_FOLDS
    OUT.mkdir(parents=True, exist_ok=True)
    c, fd, _ = B.shipped(B.FOLD)
    sc = B.Scorer(c, fd, B.FOLD)
    ocf = {}
    try:
        for mi, m in enumerate(B.MICE):
            cnn = np.load(B.OUT / f"cnn_render_f{B.FOLD}_{m}.npy")
            for arm, alpha in (("shipped", 0.0), ("fused", ALPHA)):
                blocks = [B.fuse(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[s], alpha) for s in range(4)]
                for regime, evidence in (("R4", blocks), ("R16", [np.mean(blocks, 0)])):
                    for tau in TAUS:
                        picks = [(c.posterior(x, tau) @ fd["U"].T).argmax(1) for x in evidence]
                        s = np.asarray(c.exact(picks, np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float)
                        ocf[f"{m}/{arm}/{regime}/{tau}"] = s.reshape(len(evidence), 340).mean(0)
                    B.log(f"f{B.FOLD} {m} {arm:<7} {regime:<3} " + "  ".join(
                        f"tau {tau}: {ocf[f'{m}/{arm}/{regime}/{tau}'].mean():.3f}" for tau in TAUS))
    finally:
        sc.close()
    np.savez_compressed(OUT / f"scan_f{B.FOLD}.npz", **ocf)


def stage_read():
    """Temperature picked per mouse and regime on one fold, read on the other, against the shipped temperature."""
    from siclink.paired_gate import paired_sample_bootstrap_z
    scans = {f: dict(np.load(OUT / f"scan_f{f}.npz")) for f in B.OUTER_FOLDS}
    out = {}
    for regime in ("R4", "R16"):
        for arm in ("shipped", "fused"):
            for pick, read in ((4, 5), (5, 4)):
                best = [max(TAUS, key=lambda t: scans[pick][f"{m}/{arm}/{regime}/{t}"].mean()) for m in B.MICE]
                new = np.mean([scans[read][f"{m}/{arm}/{regime}/{best[mi]}"] for mi, m in enumerate(B.MICE)], 0)
                old = np.mean([scans[read][f"{m}/{arm}/{regime}/{B.SHIPPED_TAU[mi]}"] for mi, m in enumerate(B.MICE)], 0)
                z = paired_sample_bootstrap_z(new, old, seed=505)
                out[f"{regime}/{arm}/pick_f{pick}_read_f{read}"] = dict(tau=best, shipped_tau=float(old.mean()), picked_tau=float(new.mean()),
                                                                       delta=z["delta_mean"], z=z["z"])
                B.log(f"{regime} {arm:<7} tau picked on f{pick} {best} read on f{read}: {old.mean():.3f} -> {new.mean():.3f} "
                      f"({z['delta_mean']:+.3f}, z {z['z']:.2f})")
    (OUT / "read.json").write_text(json.dumps(dict(taus=TAUS, alpha=ALPHA, shipped_tau=B.SHIPPED_TAU, reads=out), indent=1))


ALPHAS = (1.0, 1.5, 2.0, 3.0)
JOINT_TAUS = (0.08, 0.12, 0.16)
CHOICE = (0.12, 0.12)               # FAB-05 decision for the fused scorer


def stage_joint():
    """CNN weight and temperature together, per mouse. Is alpha 1.5 still right at the new temperature?"""
    assert B.FOLD in B.OUTER_FOLDS
    c, fd, _ = B.shipped(B.FOLD)
    sc = B.Scorer(c, fd, B.FOLD)
    ocf = {}
    try:
        for mi, m in enumerate(B.MICE):
            cnn = np.load(B.OUT / f"cnn_render_f{B.FOLD}_{m}.npy")
            for alpha in ALPHAS:
                blocks = [B.fuse(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[s], alpha) for s in range(4)]
                for regime, evidence in (("R4", blocks), ("R16", [np.mean(blocks, 0)])):
                    for tau in JOINT_TAUS:
                        picks = [(c.posterior(x, tau) @ fd["U"].T).argmax(1) for x in evidence]
                        s = np.asarray(c.exact(picks, np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float)
                        ocf[f"{m}/{regime}/{alpha}/{tau}"] = s.reshape(len(evidence), 340).mean(0)
                    B.log(f"f{B.FOLD} {m} {regime:<3} alpha {alpha}: " + "  ".join(
                        f"tau {tau}: {ocf[f'{m}/{regime}/{alpha}/{tau}'].mean():.3f}" for tau in JOINT_TAUS))
    finally:
        sc.close()
    np.savez_compressed(OUT / f"joint_f{B.FOLD}.npz", **ocf)


def stage_joint_read():
    from siclink.paired_gate import paired_sample_bootstrap_z
    scans = {f: dict(np.load(OUT / f"joint_f{f}.npz")) for f in B.OUTER_FOLDS}
    grid = [(a, t) for a in ALPHAS for t in JOINT_TAUS]
    out = {}
    for regime in ("R4", "R16"):
        for pick, read in ((4, 5), (5, 4)):
            best = [max(grid, key=lambda g: scans[pick][f"{m}/{regime}/{g[0]}/{g[1]}"].mean()) for m in B.MICE]
            new = np.mean([scans[read][f"{m}/{regime}/{best[mi][0]}/{best[mi][1]}"] for mi, m in enumerate(B.MICE)], 0)
            old = np.mean([scans[read][f"{m}/{regime}/{ALPHA}/{CHOICE[mi]}"] for mi, m in enumerate(B.MICE)], 0)
            z = paired_sample_bootstrap_z(new, old, seed=506)
            out[f"{regime}/pick_f{pick}_read_f{read}"] = dict(alpha_tau=best, reference=float(old.mean()), picked=float(new.mean()), delta=z["delta_mean"], z=z["z"])
            B.log(f"{regime} (alpha, tau) picked on f{pick} {best} read on f{read}: alpha 1.5 tau {CHOICE} {old.mean():.3f} -> {new.mean():.3f} "
                  f"({z['delta_mean']:+.3f}, z {z['z']:.2f})")
    (OUT / "joint_read.json").write_text(json.dumps(dict(alphas=ALPHAS, taus=JOINT_TAUS, reference=dict(alpha=ALPHA, tau=CHOICE), reads=out), indent=1))


def stage_decision():
    """Fused scorer at the FAB-05 temperatures against the shipped scorer at the shipped temperatures."""
    from siclink.paired_gate import paired_sample_bootstrap_z
    out = {}
    for f in B.OUTER_FOLDS:
        scan = dict(np.load(OUT / f"scan_f{f}.npz"))
        for regime in ("R4", "R16"):
            new = np.mean([scan[f"{m}/fused/{regime}/{CHOICE[mi]}"] for mi, m in enumerate(B.MICE)], 0)
            old = np.mean([scan[f"{m}/shipped/{regime}/{B.SHIPPED_TAU[mi]}"] for mi, m in enumerate(B.MICE)], 0)
            z = paired_sample_bootstrap_z(new, old, seed=507)
            by_mouse = {m: float(scan[f"{m}/fused/{regime}/{CHOICE[mi]}"].mean() - scan[f"{m}/shipped/{regime}/{B.SHIPPED_TAU[mi]}"].mean())
                        for mi, m in enumerate(B.MICE)}
            out[f"f{f}/{regime}"] = dict(shipped=float(old.mean()), fused=float(new.mean()), delta=z["delta_mean"], z=z["z"], delta_by_mouse=by_mouse)
            B.log(f"f{f} {regime}: shipped tau {B.SHIPPED_TAU} {old.mean():.3f} -> fused tau {CHOICE} {new.mean():.3f} "
                  f"({z['delta_mean']:+.3f}, z {z['z']:.2f}) by mouse {({k: round(v, 3) for k, v in by_mouse.items()})}")
    (OUT / "decision.json").write_text(json.dumps(dict(alpha=ALPHA, tau=CHOICE, shipped_tau=B.SHIPPED_TAU, reads=out), indent=1))


if __name__ == "__main__":
    globals()[f"stage_{sys.argv[1]}"]()
