"""FAB-21 (CPU): label-free public check for EU mix w=0.95 vs FAB-07 fused decode. No NPZ write."""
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

OUT = Path("fab/runs/fab21_eumix_public")
SRC = Path("runs/fab03_t1_cleanroom")
NAMES = ("R10a", "R10b", "R20")
TAU = (0.12, 0.12)
W = 0.95


def pack():
    with np.load(SRC / "cand_shipped.npz") as z:
        util, ids, live = z["util"], z["ids"], z["live"]
    with np.load(SRC / "square_CleanTail340.npz") as z:
        pix, cnn = z["pix"], {n: z[f"cnn_{n}"].astype(np.float64) for n in NAMES}
    with np.load(".cache_tmp/exp99_t1_cal/public_exp85_logits.npz") as z:
        ship = dict(zip(NAMES, z["logits"].astype(np.float64)))
    return util, ids, pix, ship, cnn, live


def eu_mix_decode(Lship, Lfused, util):
    from scripts.exp32_expected_ocf import posterior

    picks = []
    for b in range(8):
        mi = b // 4
        ps = posterior(Lship[b], TAU[mi]) @ util.T
        pf = posterior(Lfused[b], TAU[mi]) @ util.T
        picks.append(((1 - W) * ps + W * pf).argmax(1))
    return np.stack(picks)


def label_free(pix, pick_a, pick_b):
    halves = T.pair_ocf(pix[pick_a].reshape(-1, 64, 64), pix[pick_b].reshape(-1, 64, 64)).reshape(8, 340)
    return dict(
        id_10v10_pct={m: float((pick_a[sl] == pick_b[sl]).mean() * 100) for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))},
        split_half_pairwise_ocf={m: float(halves[sl].mean()) for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))},
    )


def stage_all():
    OUT.mkdir(parents=True, exist_ok=True)
    util, ids, pix, ship, cnn, live = pack()
    fused = {n: T.fuse(ship[n], cnn[n]) for n in NAMES}
    base = {n: S.decode(fused[n], util, TAU) for n in NAMES}
    mix = eu_mix_decode(ship["R20"], fused["R20"], util)
    mix_halves = eu_mix_decode(ship["R10a"], fused["R10a"], util), eu_mix_decode(ship["R10b"], fused["R10b"], util)
    report = dict(
        w=W,
        fused_baseline=label_free(pix, base["R10a"], base["R10b"]),
        eu_mix_95=dict(
            changed_vs_fused_r20_pct=float((mix != base["R20"]).mean() * 100),
            changed_vs_live_pct=float((mix != live).mean() * 100),
            **label_free(pix, mix_halves[0], mix_halves[1]),
        ),
        per_mouse_changed_pct={m: float((mix[sl] != base["R20"][sl]).mean() * 100) for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))},
        default_npz_unchanged=True,
        submitted=False,
    )
    (OUT / "public.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    assert guard.verified()


if __name__ == "__main__":
    stage_all()