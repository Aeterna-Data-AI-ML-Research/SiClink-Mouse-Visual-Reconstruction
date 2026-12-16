"""FAB-12 (CPU): if fused EU best is much worse than shipped EU best for a query, keep shipped pick."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"
assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"

ALPHA, TAU = 1.5, (0.12, 0.12)
MARGIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0


def eu_pick(c, fd, L, mi):
    p = c.posterior(L, TAU[mi])
    eu = p @ fd["U"].T
    return eu.argmax(1), eu.max(1)


def eval_fold(fold):
    B.FOLD = fold
    c, fd, _ = B.shipped(fold)
    sc = B.Scorer(c, fd, fold)
    glyphs = []
    try:
        for mi, m in enumerate(B.MICE):
            cnn = np.load(B.OUT / f"cnn_render_f{fold}_{m}.npy")
            for s in range(4):
                ship = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                fused = B.fuse(ship, cnn[s], ALPHA)
                pf, ef = eu_pick(c, fd, fused, mi)
                ps, es = eu_pick(c, fd, ship, mi)
                pick = np.where(ef - es >= MARGIN, pf, ps)
                s = np.asarray(c.exact([pick], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float)
                glyphs.append(s.ravel())
        return np.concatenate(glyphs)
    finally:
        sc.close()


if __name__ == "__main__":
    from siclink.paired_gate import paired_sample_bootstrap_z
    B.FOLD = 4
    g_base = eval_fold(4)
    # rebuild baseline fused only at fold 4
    def base_fused(f):
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        sc = B.Scorer(c, fd, f)
        out = []
        try:
            for mi, m in enumerate(B.MICE):
                cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
                for s in range(4):
                    L = B.fuse(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[s], ALPHA)
                    pick = eu_pick(c, fd, L, mi)[0]
                    out.append(np.asarray(c.exact([pick], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float).ravel())
        finally:
            sc.close()
        return np.concatenate(out)
    reads = {}
    for f in B.OUTER_FOLDS:
        g0 = base_fused(f)
        g1 = eval_fold(f)
        z = paired_sample_bootstrap_z(g1, g0, seed=512 + f)
        reads[f"f{f}"] = dict(fused=float(g0.mean()), guard=float(g1.mean()), delta=z["delta_mean"], z=z["z"],
                               margin=MARGIN)
    print(json.dumps(reads, indent=1))