"""EXP280: how sure is the pass of labelled Task 3 training trials?

A neighbour counts as known in the decode only when its pass certainty is above 0.8.
This counts labelled repeats below that line, by recording. No hidden label is used
beyond the rehearsal mask already used to build the decode.

usage: t3pass.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp256_order_v2"))
from clues7 import sets
from passchain import G

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")

for mouse in ("mice1", "mice2"):
    H = sets(mouse, "p2")
    post = np.load(OUT / f"passes_t2_{mouse}.npz")
    for j in range(1, 5):
        P = post[f"post{j}"]  # expected [G, 4, 5] or similar
        h = H[j]
        known = np.ones((G, 4), bool)
        known[h, 3] = False
        if P.ndim != 3:
            print(mouse, j, "unexpected post shape", P.shape)
            continue
        sure = P.max(2) > 0.8
        lab = known
        print(
            f"{mouse} rec {j}: labelled {int(lab.sum())}  pass unsure {int((lab & ~sure).sum())} "
            f"({(lab & ~sure).sum()/lab.sum():.3f})  certainty median {np.median(P.max(2)[lab]):.3f}"
        )
print("done")
