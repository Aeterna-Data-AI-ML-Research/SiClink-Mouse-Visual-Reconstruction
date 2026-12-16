"""FAB-03 wide universe: where do the 40 unidentified Task 1 glyphs come from?

Columns: the whole Level-1 table (3,500 glyphs, MIT; that is the 2,748 training glyphs, the 300
identified unseen glyphs and the 452 glyphs with 14 or more strokes) followed by the 1,500
out-of-table pool glyphs. All renders come from the clean-room generator.

    python -B -m fab.fab03_universe ship     # shipped evidence (CPU)
    python -B -m fab.fab03_universe cnn      # CNN evidence (MPS)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import fab.cleanroom as guard
from fab import fab03_render as R
from fab import fab03_shipped as S

OUT = Path("runs/fab03_t1_cleanroom")
NAMES = ("R20", "R10a", "R10b")


def columns():
    """Characters, gray renders and the group of every column."""
    gen = json.loads((OUT / "generator.json").read_text())
    table = R.table()
    gray = np.load(OUT / "level1_gray.npy")
    with np.load(OUT / "pool.npz") as z:
        pool, pool_gray = [str(c) for c in z["chars"]], z["gray"]
    group = np.full(3500 + len(pool), "pool", dtype=object)
    group[:3500] = "table_14plus"
    group[np.array(gen["train_rank"])] = "train"
    rank = {c: i for i, c in enumerate(table)}
    group[[rank[c] for c in gen["unseen_chars"]]] = "locked"
    group[[rank[c] for c in gen["tail40_chars"]]] = "tail40"
    assert [(group == g).sum() for g in ("train", "locked", "tail40", "table_14plus", "pool")] == [2748, 300, 40, 412, len(pool)]
    return table + pool, np.concatenate([gray, pool_gray]), group


def stage_ship():
    chars, gray, _ = columns()
    fused, _ = S.shipped(R.binarize(gray), NAMES, refine=False)
    np.savez(OUT / "wide_ship.npz", **{n: fused[n] for n in NAMES})
    print("shipped evidence", fused["R20"].shape, flush=True)


def stage_cnn():
    from fab import fab03_cnn as C
    _, gray, _ = columns()
    out = {n: [] for n in NAMES}
    for m in S.MICE:
        t = C.templates_of(C.full_nets(m), gray)
        np.save(OUT / f"wide_templates_{m}.npy", t.astype(np.float32))
        for n in NAMES:
            out[n].append(C.ll_saved(m, t, n))
        print("CNN evidence", m, t.shape, flush=True)
    np.savez(OUT / "wide_cnn.npz", **{n: np.concatenate(out[n]).astype(np.float32) for n in NAMES})


if __name__ == "__main__":
    globals()[f"stage_{sys.argv[1]}"]()
    assert guard.verified()
