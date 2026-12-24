"""FAB-11 (CPU): fuse shipped + CNN, then mean fused logits across the 4 sessions per mouse before EU decode.

Fold reads (fab05/fab10) show large R16 gains vs single-session R4; public blocks may sit between.
Not the default candidate; saved beside task1_fused_2720.npz.

    python -B -m fab.fab11_logit_pool build
    python -B -m fab.fab11_logit_pool fold_read
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import fab.cleanroom as guard
from fab import fab03_shipped as S
from fab import fab03_t1_cleanroom as T

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"
assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"

SRC = Path("runs/fab03_t1_cleanroom")
CHAIN = Path("runs/fab04_t1_chain")
OUT = Path("runs/fab11_logit_pool")
TAU = (0.12, 0.12)
ALPHA = 1.5
NAMES = ("R10a", "R10b", "R20")


def fused_logits():
    with np.load(SRC / "cand_shipped.npz") as z:
        util, ids, live = z["util"], z["ids"], z["live"]
    with np.load(SRC / "square_CleanTail340.npz") as z:
        pix, cnn = z["pix"], {n: z[f"cnn_{n}"].astype(np.float64) for n in NAMES}
    with np.load(".cache_tmp/exp99_t1_cal/public_exp85_logits.npz") as z:
        ship = dict(zip(NAMES, z["logits"].astype(np.float64)))
    fused = {n: T.fuse(ship[n], cnn[n]) for n in NAMES}
    return util, ids, live, pix, fused


def pool_decode(fused, util, tau):
    from scripts.exp32_expected_ocf import posterior
    pick = {}
    for n in NAMES:
        blocks = []
        for mi in range(2):
            sl = slice(mi * 4, mi * 4 + 4)
            mean_l = fused[n][sl].mean(0)
            p = (posterior(mean_l, tau[mi]) @ util.T).argmax(1)
            for s in range(4):
                blocks.append(p)
        pick[n] = np.stack(blocks)
    return pick


def stage_build():
    OUT.mkdir(parents=True, exist_ok=True)
    util, ids, live, pix, fused = fused_logits()
    per_session = {n: S.decode(fused[n], util, TAU) for n in NAMES}
    pooled = pool_decode(fused, util, TAU)
    halves_ps = T.pair_ocf(pix[per_session["R10a"]].reshape(-1, 64, 64), pix[per_session["R10b"]].reshape(-1, 64, 64)).reshape(8, 340)
    halves_po = T.pair_ocf(pix[pooled["R10a"]].reshape(-1, 64, 64), pix[pooled["R10b"]].reshape(-1, 64, 64)).reshape(8, 340)
    stats = dict(
        per_session=dict(id_10v10_pct={m: float((per_session["R10a"][sl] == per_session["R10b"][sl]).mean() * 100)
                                       for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))},
                         split_half={m: float(halves_ps[sl].mean()) for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))}),
        logit_pool=dict(changed_vs_per_session_pct=float((pooled["R20"] != per_session["R20"]).mean() * 100),
                        id_10v10_pct={m: float((pooled["R10a"][sl] == pooled["R10b"][sl]).mean() * 100)
                                      for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))},
                        split_half={m: float(halves_po[sl].mean()) for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))}),
    )
    pixels = pix[pooled["R20"]].reshape(2720, 64, 64)
    path = CHAIN / "task1_fused_logitpool_2720.npz"
    np.savez_compressed(path, sample_id=ids.ravel(), pixels=pixels, choice=pooled["R20"].ravel(), tau=np.array(TAU),
                        alpha=ALPHA, decode="mean fused logits over 4 sessions per mouse, then EU", submitted=False)
    (OUT / "REPORT.json").write_text(json.dumps(dict(file=str(path), default_left="task1_fused_2720.npz", stats=stats, submitted=False), indent=1))
    print(json.dumps(stats), flush=True)
    assert guard.verified()


def stage_fold_read():
    from siclink.paired_gate import paired_sample_bootstrap_z
    import fab.fab02_t1_shipped_fusion as B
    rows = {}
    glyphs = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        sc = B.Scorer(c, fd, f)
        try:
            for mi, m in enumerate(B.MICE):
                cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
                blocks = [B.fuse(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[s], ALPHA) for s in range(4)]
                picks_ps = [(c.posterior(blocks[s], TAU[mi]) @ fd["U"].T).argmax(1) for s in range(4)]
                s_ps = np.asarray(c.exact(picks_ps, np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float)
                mean_l = np.mean(blocks, 0)
                pick_po = (c.posterior(mean_l, TAU[mi]) @ fd["U"].T).argmax(1)
                s_po = np.asarray(c.exact([pick_po], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float).ravel()
                glyphs[(f, m, "ps")] = s_ps.mean(0)
                glyphs[(f, m, "po")] = s_po
        finally:
            sc.close()
    reads = {}
    for pick, read in ((4, 5), (5, 4)):
        g0 = np.concatenate([glyphs[(read, m, "ps")] for m in B.MICE])
        g1 = np.concatenate([glyphs[(read, m, "po")] for m in B.MICE])
        z = paired_sample_bootstrap_z(g1, g0, seed=411 + read)
        reads[f"f{pick}->f{read}"] = dict(per_session=float(g0.mean()), logit_pool=float(g1.mean()), delta=z["delta_mean"], z=z["z"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fold_read.json").write_text(json.dumps(reads, indent=1))
    print(json.dumps(reads, indent=1), flush=True)


if __name__ == "__main__":
    import sys
    globals()[f"stage_{sys.argv[1]}"]()