"""FAB-13 (CPU): margin-gated CNN fusion and R10-half consensus on fused decode.

Not logit-pool, not CNN-alone, not gray expected-OCF.

    python -B -m fab.fab13_decode_variants all
    python -B -m fab.fab13_decode_variants public
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

import fab.cleanroom as guard
from fab import fab03_shipped as S
from fab import fab03_t1_cleanroom as T

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"
assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"

OUT = Path("fab/runs/fab13_variants")
SRC = Path("runs/fab03_t1_cleanroom")
NAMES = ("R10a", "R10b", "R20")
TAU = (0.12, 0.12)
ALPHA = 1.5


def pack():
    with np.load(SRC / "cand_shipped.npz") as z:
        util, ids = z["util"], z["ids"]
    with np.load(SRC / "square_CleanTail340.npz") as z:
        pix, cnn = z["pix"], {n: z[f"cnn_{n}"].astype(np.float64) for n in NAMES}
    with np.load(".cache_tmp/exp99_t1_cal/public_exp85_logits.npz") as z:
        ship = dict(zip(NAMES, z["logits"].astype(np.float64)))
    return util, ids, pix, ship, cnn


def margin_gated_fuse(ship, cnn, mi):
    from scripts.exp32_expected_ocf import posterior
    p = posterior(ship, TAU[mi])
    gap = np.sort(p, 1)[:, -1] - np.sort(p, 1)[:, -2]
    g = np.clip(gap / np.maximum(np.median(gap), 1e-9), 0.0, 1.0)[:, None]
    return ship + (ALPHA * g) * T.rowz(cnn) * ship.std(1, keepdims=True)


def eval_fold():
    import fab.fab02_t1_shipped_fusion as B
    from siclink.paired_gate import paired_sample_bootstrap_z
    store = {}
    for f in B.OUTER_FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        sc = B.Scorer(c, fd, f)
        try:
            ar = {k: [] for k in ("baseline", "margin_gate")}
            for mi, m in enumerate(B.MICE):
                cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
                for s in range(4):
                    sh = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                    for key, L in (
                        ("baseline", B.fuse(sh, cnn[s], ALPHA)),
                        ("margin_gate", margin_gated_fuse(sh, cnn[s], mi)),
                    ):
                        pick = (c.posterior(L, TAU[mi]) @ fd["U"].T).argmax(1)
                        ar[key].append(np.asarray(
                            c.exact([pick], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float).ravel())
            store[f] = {k: np.concatenate(v) for k, v in ar.items()}
        finally:
            sc.close()
    reads = {}
    for pick, read in ((4, 5), (5, 4)):
        z = paired_sample_bootstrap_z(store[read]["margin_gate"], store[read]["baseline"], seed=613 + read)
        reads[f"f{pick}->f{read}"] = dict(
            baseline=float(store[read]["baseline"].mean()),
            margin_gate=float(store[read]["margin_gate"].mean()),
            delta=z["delta_mean"], z=z["z"])
    return reads


def label_free(pix, pick_a, pick_b):
    halves = T.pair_ocf(pix[pick_a].reshape(-1, 64, 64), pix[pick_b].reshape(-1, 64, 64)).reshape(8, 340)
    return dict(
        id_10v10_pct={m: float((pick_a[sl] == pick_b[sl]).mean() * 100) for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))},
        split_half_pairwise_ocf={m: float(halves[sl].mean()) for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))},
    )


def stage_public():
    OUT.mkdir(parents=True, exist_ok=True)
    util, ids, pix, ship, cnn = pack()
    fused = {n: T.fuse(ship[n], cnn[n]) for n in NAMES}
    gated = np.stack([margin_gated_fuse(ship["R20"][b], cnn["R20"][b], b // 4) for b in range(8)])
    dec = {n: S.decode(fused[n], util, TAU) for n in NAMES}
    gate = S.decode(gated, util, TAU)
    cons = np.where(dec["R10a"] == dec["R10b"], dec["R10a"], dec["R20"])
    stats = dict(
        r20_fused=label_free(pix, dec["R10a"], dec["R10b"]),
        r10_consensus=dict(changed_vs_r20_pct=float((cons != dec["R20"]).mean() * 100),
                           **label_free(pix, dec["R10a"], dec["R10b"])),
        margin_gate=dict(changed_vs_r20_pct=float((gate != dec["R20"]).mean() * 100),
                         **label_free(pix, S.decode(np.stack([margin_gated_fuse(ship["R10a"][b], cnn["R10a"][b], b // 4) for b in range(8)]), util, TAU),
                                      S.decode(np.stack([margin_gated_fuse(ship["R10b"][b], cnn["R10b"][b], b // 4) for b in range(8)]), util, TAU))),
    )
    (OUT / "public.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)
    assert guard.verified()


def stage_all():
    OUT.mkdir(parents=True, exist_ok=True)
    reads = eval_fold()
    util, _, pix, ship, cnn = pack()
    fused = {n: T.fuse(ship[n], cnn[n]) for n in NAMES}
    dec = {n: S.decode(fused[n], util, TAU) for n in NAMES}
    cons = np.where(dec["R10a"] == dec["R10b"], dec["R10a"], dec["R20"])
    report = dict(fold_margin_gate=reads, public_consensus_changed_pct=float((cons != dec["R20"]).mean() * 100), submitted=False)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    globals()[f"stage_{sys.argv[1]}"]()