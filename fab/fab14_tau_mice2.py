"""FAB-14 (CPU): asymmetric fused tau (0.12, 0.16) and (0.08, 0.12) vs baseline."""
from __future__ import annotations
import json, os
import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B
import numpy as np
from siclink.paired_gate import paired_sample_bootstrap_z

assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
ALPHA = 1.5
BASE = (0.12, 0.12)
CANDS = ((0.12, 0.16), (0.08, 0.12))


def glyphs(tau):
    out = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        sc = B.Scorer(c, fd, f)
        try:
            ch = []
            for mi, m in enumerate(B.MICE):
                cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
                for s in range(4):
                    L = B.fuse(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[s], ALPHA)
                    p = (c.posterior(L, tau[mi]) @ fd["U"].T).argmax(1)
                    ch.append(np.asarray(c.exact([p], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float).ravel())
            out[f] = np.concatenate(ch)
        finally:
            sc.close()
    return out


if __name__ == "__main__":
    G = {BASE: glyphs(BASE), **{t: glyphs(t) for t in CANDS}}
    reads = {}
    for tau in CANDS:
        for pick, read in ((4, 5), (5, 4)):
            z = paired_sample_bootstrap_z(G[tau][read], G[BASE][read], seed=815 + read)
            reads[f"{tau} f{pick}->f{read}"] = dict(delta=z["delta_mean"], z=z["z"])
    print(json.dumps(reads, indent=1))