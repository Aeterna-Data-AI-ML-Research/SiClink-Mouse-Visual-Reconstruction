"""FAB-26 (CPU): convex pixel mix when shipped-τ vs fused picks differ (nested f4↔f5)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"

OUT = Path("fab/runs/fab26_pixel_mix")
ALPHA = 1.5
TAU_FUSED = (0.12, 0.12)
TAU_SHIP = (0.16, 0.12)
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
GATE = dict(delta=0.30, z=2.5)


def pick_scores(pix, imgs, picks):
    from siclink.metrics import eval_ocf_uint8

    return eval_ocf_uint8(pix[picks], imgs, device="cpu", batch_size=64).astype(np.float64)


def block_scores(pix, imgs, ps, pf, lam):
    if lam >= 1.0:
        return pick_scores(pix, imgs, pf)
    if lam <= 0.0:
        return pick_scores(pix, imgs, ps)
    base = pick_scores(pix, imgs, pf)
    mask = ps != pf
    if not mask.any():
        return base
    from siclink.metrics import eval_ocf_uint8

    qs = np.flatnonzero(mask)
    i, j = ps[qs], pf[qs]
    mix = (1.0 - lam) * pix[i].astype(np.float64) + lam * pix[j].astype(np.float64)
    preds = np.clip(np.rint(mix), 0, 255).astype(np.uint8)
    out = base.copy()
    out[qs] = eval_ocf_uint8(preds, imgs[qs], device="cpu", batch_size=32)
    return out


def fold_vectors():
    store = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        pix, imgs = fd["pix"], fd["imgs"]
        arms = {f"lam_{lam}": [] for lam in LAMBDAS}
        arms["baseline_fused"] = []
        for mi, m in enumerate(B.MICE):
            cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
            for s in range(4):
                sh = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                Lf = B.fuse(sh, cnn[s], ALPHA)
                ps = (c.posterior(sh, TAU_SHIP[mi]) @ fd["U"].T).argmax(1)
                pf = (c.posterior(Lf, TAU_FUSED[mi]) @ fd["U"].T).argmax(1)
                arms["baseline_fused"].append(block_scores(pix, imgs, ps, pf, 1.0))
                for lam in LAMBDAS:
                    arms[f"lam_{lam}"].append(block_scores(pix, imgs, ps, pf, lam))
        store[f] = {k: np.concatenate(v) for k, v in arms.items()}
    return store


def stage_all():
    from siclink.paired_gate import paired_sample_bootstrap_z

    OUT.mkdir(parents=True, exist_ok=True)
    store = fold_vectors()
    reads, verdict = {}, {}
    for pick, read in ((4, 5), (5, 4)):
        g0 = store[read]["baseline_fused"]
        for lam in LAMBDAS:
            if lam == 1.0:
                continue
            name = f"lam_{lam}"
            z = paired_sample_bootstrap_z(store[read][name], g0, seed=926 + read + int(lam * 100))
            reads[f"f{pick}->f{read}/{name}"] = dict(
                baseline=float(g0.mean()), variant=float(store[read][name].mean()),
                delta=z["delta_mean"], z=z["z"], lambda_mix=lam)
            verdict[name] = verdict.get(name, True) and (z["delta_mean"] >= GATE["delta"] and z["z"] >= GATE["z"])
    np.testing.assert_allclose(store[4]["lam_1.0"], store[4]["baseline_fused"], atol=0.05)
    np.testing.assert_allclose(store[5]["lam_1.0"], store[5]["baseline_fused"], atol=0.05)
    report = dict(reads=reads, gate=GATE, lambdas=LAMBDAS, pass_any=any(verdict.values()), per_variant_pass=verdict, submitted=False)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    stage_all()