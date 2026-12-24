"""FAB-25 (CPU): re-score EXP231 fold-0 outer from cached L_exp192 + L_cnn (no MPS, no train)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))

import fab.cleanroom  # noqa: F401

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"

OUT = Path("fab/runs/fab25_exp231_f0_w")
FOLD = 0
MICE = ("mice1", "mice2")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
G = 2408


def fuse(base, other, weight):
    from scripts.exp32_gaussian import add_evidence

    if weight == 0:
        return np.asarray(base, np.float32).copy()
    return add_evidence(np.asarray(base, np.float64), np.asarray(other, np.float64), float(weight)).astype(np.float32)


def stage_all():
    from scripts.exp32_expected_ocf import posterior
    from siclink.exp121_core.common import MASTER, exact_png, fold_ctx, make_memo, util_t2

    f0 = ROOT / "runs/exp231_t2_cnn_fusion/f0"
    rep = json.loads((f0 / "REPORT.json").read_text())
    tau = float(rep["tau"])
    w_star = float(rep["w_star"])
    ctx = fold_ctx(FOLD)
    ids, pix = ctx["ids"], ctx["pix"]
    U2 = util_t2(FOLD)
    memo = make_memo("fab25_exp231_f0_w", [MASTER / f"memo_t2_f{FOLD}_run2b.npz"])
    truth = np.arange(G)
    cached = np.load(f0 / "outer_per_sample.npz")

    means = {}
    for w in ALPHAS:
        per_mouse = {}
        for mouse in MICE:
            with np.load(f0 / f"exp192_{mouse}_d3.npz") as z:
                L192 = z["L"].astype(np.float64)
            Lcnn = np.load(f0 / f"cnn_{mouse}_outer.npy").astype(np.float64)
            assert L192.shape == Lcnn.shape == (G, G)
            Lf = fuse(L192, Lcnn, w)
            p = posterior(Lf, tau)
            pred = (p @ U2.T).argmax(1).astype(np.int64)
            sc = exact_png(ids[pred], ids, pix, memo, n_workers=4)
            per_mouse[mouse] = float(sc.mean())
            if w == 0.0:
                ref = float(cached[f"EXP192_{mouse}"].mean())
                assert abs(per_mouse[mouse] - ref) < 0.05, (mouse, per_mouse[mouse], ref)
            if w == w_star:
                ref_f = float(cached[f"FUSED_{mouse}"].mean())
                assert abs(per_mouse[mouse] - ref_f) < 0.05, (mouse, per_mouse[mouse], ref_f)
        means[str(w)] = dict(per_mouse=per_mouse, pooled=float(np.mean(list(per_mouse.values()))))

    base = means["0.0"]["pooled"]
    grid = {k: dict(**v, delta_pooled=v["pooled"] - base) for k, v in means.items()}
    report = dict(
        fold=FOLD, tau=tau, w_star=w_star, alphas=ALPHAS, means=grid,
        exp231_verdict=rep["verdict"], exp231_fused_delta=rep["vs_exp192"]["FUSED"]["delta_mean"],
        note="CPU re-score from cached logits only; no checkpoint load", submitted=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    stage_all()