"""EXP280: Task 3 rehearsal OCF split by whether the hidden trial's place is known.

Place comes from the order solver that hid the rehearsal labels (joint_g3h),
threshold 0.8, as in the earlier error notes. Live rule, official OCF table,
full hidden set.

usage: t3place.py
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/exp256_order_v2"))
from bnet2 import places

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
TAB = np.load("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3/table2.npy").astype("f4")
G = 2748
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])

for name, mouse in (("b33w", "mice1"), ("b24w", "mice2")):
    known_s, unk_s = [], []
    for j in range(1, 5):
        h = hidden(mouse, j)
        P = np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy").astype("f4")[G:]
        P = np.maximum(P, 0)
        P /= P.sum(1, keepdims=True)
        c = P.argmax(1)
        k = np.flatnonzero(P.max(1) <= 0.5)
        if len(k):
            c[k] = (P[k] @ TAB.T).argmax(1)
        at = places(mouse, j, "g3h", 0.2)
        known = at[:, h].max(0) >= 0
        ocf = TAB[c, h]
        known_s.append(ocf[known])
        unk_s.append(ocf[~known])
        print(
            f"{name} {mouse} rec {j}: place known {known.mean():.3f}  "
            f"OCF known {ocf[known].mean():.2f}  unknown {ocf[~known].mean() if (~known).any() else float('nan'):.2f}  "
            f"right known {100*(c[known]==h[known]).mean():.1f}%  unknown {100*(c[~known]==h[~known]).mean() if (~known).any() else float('nan'):.1f}%",
            flush=True,
        )
    ks, us = np.concatenate(known_s), np.concatenate(unk_s)
    print(f"{name} {mouse} ALL: known n={len(ks)} OCF {ks.mean():.2f} | unknown n={len(us)} OCF {us.mean():.2f}")
print("done")
