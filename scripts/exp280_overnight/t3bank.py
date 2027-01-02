"""EXP280: official rehearsal OCF of every stored Task 3 posterior that has all 4 recordings.

The live file uses b33w / b24w with the pack7 rule (likeliest character above 50%
certainty, else best expected score). A stored posterior is only a candidate if its
rehearsal file has 3,297 rows. Posteriors that used the hidden labels are not promoted.

usage: t3bank.py
"""
from pathlib import Path

import numpy as np

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
TAB = np.load("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3/table2.npy").astype("f4")
G = 2748
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])


def live_ocf(P, h):
    P = np.maximum(P.astype("f4"), 0)
    P /= P.sum(1, keepdims=True)
    c = P.argmax(1)
    k = np.flatnonzero(P.max(1) <= 0.5)
    if len(k):
        c[k] = (P[k] @ TAB.T).argmax(1)
    return float(TAB[c, h].mean()), float((c == h).mean())


names = {}
for p in OUT.glob("ctx_*_mice1_1.npy"):
    name = p.name[4 : -len("_mice1_1.npy")]
    names.setdefault(name, set()).add("mice1")
for p in OUT.glob("ctx_*_mice2_1.npy"):
    name = p.name[4 : -len("_mice2_1.npy")]
    names.setdefault(name, set()).add("mice2")

for name in sorted(names):
    bits = []
    ok = True
    for mouse in ("mice1", "mice2"):
        if mouse not in names[name]:
            ok = False
            break
        scores, rights = [], []
        for j in range(1, 5):
            f = OUT / f"ctx_{name}_{mouse}_{j}.npy"
            if not f.exists():
                ok = False
                break
            A = np.load(f, mmap_mode="r")
            if A.shape[0] != G + int(0.2 * G):
                ok = False
                break
            h = hidden(mouse, j)
            s, r = live_ocf(np.asarray(A[G:]), h)
            scores.append(s)
            rights.append(r)
        if not ok:
            break
        bits.append(f"{mouse} {np.mean(scores):.2f} ({100*np.mean(rights):.1f}%)")
    if ok and len(bits) == 2:
        print(f"{name}: " + "  ".join(bits), flush=True)
print("done")
