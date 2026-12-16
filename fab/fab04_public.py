"""FAB-04 on the public Task 1 blocks: label-free checks of cross-session pooling.

No labels exist for these blocks, so nothing here is an OCF score. Local only, no submission.

    python -B -m fab.fab04_public

Per mouse and trial set it prints
- the share of neural one-to-one links that equal the decoder-implied link. On the folds this equals the true
  link accuracy within 0.01 (`fab04_real_links worlds`), so it is read as the link accuracy;
- the 10-vs-10 identity agreement of per-session and pooled decisions at the frozen fold settings;
- the cross-decoder check: one decoder is pooled across sessions and compared with the other decoder left
  per-session. On the folds a drop of 0.07 or more goes with a top-1 loss (`fab04_real_links cross`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import fab.cleanroom as guard
from fab import fab03_cnn as CN
from fab import fab03_shipped as S
from fab import fab04_chain as C
from fab import fab04_pool as P

OUT = Path("runs/fab04_t1_chain")
SRC = Path("runs/fab03_t1_cleanroom")
NAMES = ("R10a", "R10b", "R20")
TAU = (0.16, 0.12)
W_CNN = 1.5
GRID = ((0.3, 1), (1.0, 1), (1.0, 3))


def evidence():
    """Per-session logits on the shipped 340 bank: live shipped, CNN, and shipped + 1.5 x CNN."""
    with np.load(".cache_tmp/exp99_t1_cal/public_exp85_logits.npz") as z:
        ship = dict(zip(("R10a", "R10b", "R20"), z["logits"].astype(np.float64)))
    with np.load(SRC / "cnn_cand.npz") as z:
        cnn = {n: z[n].astype(np.float64) for n in NAMES}
    fused = {n: ship[n] + W_CNN * C.rowz(cnn[n]) * ship[n].std(-1, keepdims=True) for n in NAMES}
    return dict(ship=ship, cnn=cnn, fused=fused)


def link_agreement(sim, posteriors):
    dec = [C.hungarian(np.log(p + 1e-9)) for p in posteriors]
    out = []
    for s in range(4):
        for t in range(4):
            if s != t:
                inv = np.empty(340, int)
                inv[dec[t]] = np.arange(340)
                out.append(np.mean(C.hungarian(sim[s][t]) == inv[dec[s]]))
    return float(np.mean(out))


def main():
    from scripts.exp32_expected_ocf import posterior
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(Path("fab/runs/fab04_chain/frozen.json").read_text())["settings"]["pool"]
    ev = evidence()
    with np.load(SRC / "square_CAND_BITS.npz") as z:
        util = z["util"]
    stats = {}
    for mi, m in enumerate(S.MICE):
        z = CN.test_trials(m).astype(np.float64)
        sim = {n: P.similarity(z[:, :, S.SLICES[n]]) for n in NAMES}
        post = {k: {n: [posterior(v[n][4 * mi + s], TAU[mi]).astype(np.float64) for s in range(4)] for n in NAMES} for k, v in ev.items()}
        agree = {n: link_agreement(sim[n], post["fused"][n]) for n in NAMES}
        picks = {}
        for n in ("R10a", "R10b"):
            pooled = P.pool(post["fused"][n], sim[n], accuracy=agree[n], **frozen)
            picks[n] = (np.stack([(p @ util.T).argmax(1) for p in post["fused"][n]]), np.stack([(p @ util.T).argmax(1) for p in pooled]))
        ids = {k: np.stack([p.argmax(1) for p in post[k]["R20"]]) for k in ("ship", "cnn")}
        cross = {}
        for stated in (0.1, 0.3, 0.5):
            for lam, rounds in GRID:
                for a, b in (("ship", "cnn"), ("cnn", "ship")):
                    pid = np.stack([p.argmax(1) for p in P.pool(post[a]["R20"], sim["R20"], stated, rounds=rounds, lam=lam)])
                    cross[f"stated {stated} lam {lam} r{rounds}: {a} pooled vs per-session {b}"] = float(np.mean(pid == ids[b]) - np.mean(ids[a] == ids[b]))
        stats[m] = dict(
            link_accuracy_estimate=agree,
            id_10v10_per_session=float(np.mean(picks["R10a"][0] == picks["R10b"][0]) * 100),
            id_10v10_pooled_frozen_settings=float(np.mean(picks["R10a"][1] == picks["R10b"][1]) * 100),
            shipped_vs_cnn_agreement_R20=float(np.mean(ids["ship"] == ids["cnn"])), cross_decoder_change_R20=cross)
        print(m, json.dumps(stats[m], indent=1), flush=True)
    (OUT / "public_stats.json").write_text(json.dumps(dict(frozen=frozen, stats=stats, verdict="pooling rejected", submitted=False), indent=1))
    assert guard.verified()


if __name__ == "__main__":
    main()
