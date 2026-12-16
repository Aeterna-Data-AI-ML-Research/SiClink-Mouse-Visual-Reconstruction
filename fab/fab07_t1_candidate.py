"""FAB-07: Task 1 candidate predictions from what survived FAB-02..FAB-06. Local file only, no submission.

    scorer   live shipped logits (n=2,748 twin, parity with the live package) + 1.5 x CNN_2748 on exact renders
    decode   shipped posterior + forest utility, temperature 0.12 for both mice (FAB-05)
    bank     the shipped 340 identities; pixels from the clean-room generator (exact for the 2,748 training glyphs)

Not used: cross-session pooling (FAB-04, rejected), any new orphan identity (FAB-03/06, not found).

    python -B -m fab.fab07_t1_candidate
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

SRC = Path("runs/fab03_t1_cleanroom")
OUT = Path("runs/fab07_t1_candidate")
CHAIN = Path("runs/fab04_t1_chain")  # same artifact for 3-task assembly bookkeeping
NAMES = ("R10a", "R10b", "R20")
TAU_SHIPPED = (0.16, 0.12)
TAU = (0.12, 0.12)


def main():
    from scripts.exp32_expected_ocf import posterior
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(SRC / "cand_shipped.npz") as z:
        util, ids, live = z["util"], z["ids"], z["live"]
    with np.load(SRC / "square_CleanTail340.npz") as z:
        chars, pix = [str(c) for c in z["chars"]], z["pix"]
        cnn = {n: z[f"cnn_{n}"].astype(np.float64) for n in NAMES}
    assert chars == list(S.cand_bank()[0]) and pix.shape == (340, 64, 64) and set(np.unique(pix)) == {0, 255}
    with np.load(".cache_tmp/exp99_t1_cal/public_exp85_logits.npz") as z:
        ship = dict(zip(NAMES, z["logits"].astype(np.float64)))
    cached = np.load(".cache_tmp/exp100_safe/t1_full_logits.npy").astype(np.float64)
    # Gate: with no CNN term this path is the live package, row for row.
    assert (S.decode(cached, util, TAU_SHIPPED) == live).all() and (S.decode(ship["R20"], util, TAU_SHIPPED) == live).all()
    fused = {n: T.fuse(ship[n], cnn[n]) for n in NAMES}

    arms = dict(shipped_live=(ship, TAU_SHIPPED), fused_shipped_tau=(fused, TAU_SHIPPED), fused=(fused, TAU))
    stats, choice = {}, {}
    for name, (L, tau) in arms.items():
        pick = {n: S.decode(L[n], util, tau) for n in NAMES}
        halves = T.pair_ocf(pix[pick["R10a"]].reshape(-1, 64, 64), pix[pick["R10b"]].reshape(-1, 64, 64)).reshape(8, 340)
        choice[name] = pick["R20"]
        stats[name] = dict(
            tau=tau,
            decisions_changed_vs_live_pct={m: float((pick["R20"][sl] != live[sl]).mean() * 100) for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))},
            id_10v10_pct={m: float((pick["R10a"][sl] == pick["R10b"][sl]).mean() * 100) for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))},
            split_half_pairwise_ocf={m: float(halves[sl].mean()) for m, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))},
            rows_on_tail_columns_per_block=[int((p >= 300).sum()) for p in pick["R20"]],
            distinct_columns_per_block=[int(len(np.unique(p))) for p in pick["R20"]])
        print(name, json.dumps(stats[name]), flush=True)

    post = np.stack([posterior(x, TAU[b // 4]) for b, x in enumerate(fused["R20"])])
    assert (np.stack([(p @ util.T).argmax(1) for p in post]) == choice["fused"]).all()
    pixels = pix[choice["fused"]].reshape(2720, 64, 64)
    assert pixels.dtype == np.uint8 and set(np.unique(pixels)) == {0, 255} and len(set(ids.ravel())) == 2720
    alt = pix[choice["fused_shipped_tau"]].reshape(2720, 64, 64)            # same scorer at the shipped temperatures, kept as the fallback
    np.savez_compressed(OUT / "task1_fused_2720.npz", sample_id=ids.ravel(), pixels=pixels, choice=choice["fused"].ravel(),
                        pixels_shipped_tau=alt, choice_shipped_tau=choice["fused_shipped_tau"].ravel(), tau_shipped=np.array(TAU_SHIPPED),
                        posterior=post.reshape(2720, 340).astype(np.float16), bank_chars=np.array(chars), bank_pixels=pix,
                        scorer="live shipped logits (n=2,748 twin) + 1.5 * CNN_2748 on exact renders", tau=np.array(TAU), submitted=False)
    folds = json.loads(Path("fab/runs/fab05_tau/decision.json").read_text())["reads"]
    payload = dict(
        experiment="FAB-07_T1_CANDIDATE", ALLOW_KAGGLE_SUBMIT=False, NO_SUBMIT=True, submitted=False,
        file=str(OUT / "task1_fused_2720.npz"), w0_parity_with_live_package=2720, label_free=stats,
        fold_reads_fused_vs_shipped=folds,
        risks=["no labels exist for the public blocks: the fold reads use 4 trials per session or 16 pooled over sessions, the public blocks 20 trials of one session",
               "the 40 tail columns are the shipped guesses; FAB-03 and FAB-06 found no support for them and no replacement",
               "temperature 0.12 for mice1 is the choice that never loses on folds 0, 4, 5; 0.08 is better on folds 4 and 5 and worse on fold 0"],
    )
    (OUT / "REPORT_fab07.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    CHAIN.mkdir(parents=True, exist_ok=True)
    with np.load(OUT / "task1_fused_2720.npz") as z:
        np.savez_compressed(CHAIN / "task1_fused_2720.npz", **{k: z[k] for k in z.files})
    (CHAIN / "REPORT_fab07.json").write_text(json.dumps({**payload, "file": str(CHAIN / "task1_fused_2720.npz"),
                                                         "also_at": str(OUT / "task1_fused_2720.npz")}, ensure_ascii=False, indent=1))
    assert guard.verified()


if __name__ == "__main__":
    main()
