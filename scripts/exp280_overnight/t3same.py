"""EXP280: are Task 3 rehearsal errors the same characters across recordings?

Locked decode, live rule, full hidden set. For each mouse, the hidden character
sets of the four recordings overlap only by chance. This asks whether a character
missed in one recording is also hard when it is hidden in another, which would
point to the character rather than the trial.

usage: t3same.py
"""
from pathlib import Path

import numpy as np

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
TAB = np.load("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3/table2.npy").astype("f4")
G = 2748
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])

for name, mouse in (("b33w", "mice1"), ("b24w", "mice2")):
    miss = np.zeros(G, np.int16)
    seen = np.zeros(G, np.int16)
    wrong_rank = []
    for j in range(1, 5):
        h = hidden(mouse, j)
        P = np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy").astype("f4")[G:]
        P = np.maximum(P, 0)
        P /= P.sum(1, keepdims=True)
        c = P.argmax(1)
        k = np.flatnonzero(P.max(1) <= 0.5)
        if len(k):
            c[k] = (P[k] @ TAB.T).argmax(1)
        seen[h] += 1
        bad = c != h
        miss[h[bad]] += 1
        rank = (P > P[np.arange(len(h)), h][:, None]).sum(1)
        wrong_rank.append(rank[bad])
        print(f"{name} {mouse} rec {j}: wrong {int(bad.sum())}  median rank of truth when wrong {np.median(rank[bad]):.0f}")
    multi = seen >= 2
    print(
        f"{name} {mouse}: characters hidden twice or more {int(multi.sum())}; "
        f"of those missed at least once, missed in every hidden recording "
        f"{int(((miss == seen) & multi & (miss > 0)).sum())}"
    )
    # among characters hidden in two recordings, correlation of miss indicators is not paired easily.
    # Report miss count distribution.
    print(f"{name} {mouse}: miss counts", {int(k): int((miss == k).sum()) for k in range(0, 5)})
    ranks = np.concatenate(wrong_rank)
    print(
        f"{name} {mouse}: when wrong, truth rank 2-5 {( (ranks>=1)&(ranks<5) ).mean():.2f}  "
        f"6-20 {((ranks>=5)&(ranks<20)).mean():.2f}  >20 {(ranks>=20).mean():.2f}"
    )
print("done")
