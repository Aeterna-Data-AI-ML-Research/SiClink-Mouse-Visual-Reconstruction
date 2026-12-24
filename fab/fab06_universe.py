"""FAB-06: are the 40 unidentified Task 1 glyphs single components rather than compounds?

FAB-03 searched 1,500 two-component compounds. This widens the candidate set to every CJK Unified Ideograph
(U+4E00..U+9FFF) outside the Level-1 table with Unihan kTotalStrokes <= 13 that the font covers (9,336 glyphs,
single strokes and radicals included). Columns: the 300 identified unseen glyphs, then the 9,336.

    python -B -m fab.fab06_universe ship     # shipped evidence (CPU)
    python -B -m fab.fab06_universe cnn      # CNN evidence (MPS)
    python -B -m fab.fab06_universe discover
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import fab.cleanroom as guard
from fab import fab03_render as R
from fab import fab03_shipped as S
from fab import fab03_t1_cleanroom as T

OUT = Path("runs/fab03_t1_cleanroom")
NAMES = ("R20",)


def columns():
    chars, gray, _, _ = T.locked300()
    with np.load(OUT / "universe.npz") as z:
        wide, wide_gray = [str(c) for c in z["chars"]], z["gray"]
    assert not set(wide) & set(R.table()) and len(wide) == 9336
    return chars + wide, np.concatenate([gray, wide_gray])


def stage_ship():
    _, gray = columns()
    fused, _ = S.shipped(R.binarize(gray), NAMES, refine=False)
    np.savez(OUT / "uni_ship.npz", R20=fused["R20"])
    print("shipped evidence", fused["R20"].shape, flush=True)


def stage_cnn():
    from fab import fab03_cnn as C
    _, gray = columns()
    out = []
    for m in S.MICE:
        out.append(C.ll_saved(m, C.templates_of(C.full_nets(m), gray), "R20"))
        print("CNN evidence", m, out[-1].shape, flush=True)
    np.savez(OUT / "uni_cnn.npz", R20=np.concatenate(out).astype(np.float32))


def stage_discover():
    """Two-mouse orphan discovery over the 9,336, with the FAB-03 controls, and where the single strokes go."""
    from scipy.optimize import linear_sum_assignment
    chars, gray = columns()
    pool = np.array(chars[T.N_LOCK:])
    M = len(pool)
    ink = (gray >= 128).mean((1, 2))
    with np.load(OUT / "uni_ship.npz") as z:
        ship = z["R20"].astype(np.float64)
    with np.load(OUT / "uni_cnn.npz") as z:
        cnn = z["R20"].astype(np.float64)
    taus = [T.TAU[b // 4] for b in range(8)]
    rng = np.random.default_rng(T.SEED)
    hidden = np.sort(rng.choice(T.N_LOCK, 40, replace=False))
    order = np.r_[np.setdiff1d(np.arange(T.N_LOCK), hidden), T.N_LOCK + np.arange(M), hidden]
    report = {}
    for arm, x in (("shipped", ship), ("cnn", cnn), ("fused", T.fuse(ship, cnn))):
        sets = {k: T.discover(x[sl], taus=taus[sl])["pool_idx"] for k, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)), ("pooled", slice(0, 8)))}
        shuffled = x[4:].copy()
        shuffled[:, :, T.N_LOCK:] = shuffled[:, :, T.N_LOCK + rng.permutation(M)]
        ctrl = T.discover(shuffled, taus=taus[4:])["pool_idx"]
        y = x[:, :, order]
        recall = {k: int((T.discover(y[sl], n_lock=260, n_orphan=80, taus=taus[sl])["pool_idx"] >= M).sum())
                  for k, sl in (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))}
        # single strokes and radicals (ink below 6 %): do unmatched queries ever rank them first?
        first = np.zeros(2, int)
        for b in range(8):
            z = T.rowz(x[b])
            matched = linear_sum_assignment(z[:, :T.N_LOCK], maximize=True)[0]
            left = np.setdiff1d(np.arange(340), matched)
            best = z.argmax(1)
            first += [int((ink[best[left]] < 0.06).sum()), int((ink[best[matched]] < 0.06).sum())]
        agree = sorted(set(sets["mice1"]) & set(sets["mice2"]))
        report[arm] = dict(discovered={k: "".join(pool[v]) for k, v in sets.items()}, orphan40_agree=len(agree), agreed="".join(pool[agree]),
                           negctrl_agree=len(set(sets["mice1"]) & set(ctrl)), hidden_known_recall_of_40=recall,
                           low_ink_picks={k: int((ink[T.N_LOCK + v] < 0.06).sum()) for k, v in sets.items()},
                           low_ink_best_column=dict(unmatched_queries_of_320=int(first[0]), matched_queries_of_2400=int(first[1])))
        print(arm, json.dumps(report[arm], ensure_ascii=False), flush=True)
    (OUT / "discover_universe.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    globals()[f"stage_{sys.argv[1]}"]()
    assert guard.verified()
