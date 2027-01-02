"""EXP280: why a Task 3 rehearsal trial has no known neighbour.

Same known-neighbour mask as failwhere.py. An unknown neighbour is either a hidden
rehearsal trial or a labelled trial whose pass is not sure. Live rule, official OCF.

usage: t3nbr.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp256_order_v2"))
from clues6 import CH
from clues7 import rests, sets
from passchain import G

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
TAB = np.load("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3/table2.npy").astype("f4")

PV, NX = np.full(5 * G, -1), np.full(5 * G, -1)
for p, ch in CH:
    PV[p * G + ch[1:]] = p * G + ch[:-1]
    NX[p * G + ch[:-1]] = p * G + ch[1:]

for name, mouse, passes in (("b33w", "mice1", "t2"), ("b24w", "mice2", "t2")):
    H = sets(mouse, "p2")
    JR = np.load(OUT / "joint_g3r.npz")
    nm = [str(x) for x in JR["names"]]
    buckets = {k: [] for k in ("both known", "one known", "none, hidden neighbour", "none, unsure labelled", "none, other")}
    for j in range(1, 5):
        E, M, mean, xt, _ = rests(mouse, j, H, passes, 1)
        M = M.reshape(-1)
        h = H[j]
        tru = JR["post"][nm.index(f"{mouse}_{j}")][h, 3].argmax(1) * G + h
        P = np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy").astype("f4")[G:]
        P = np.maximum(P, 0)
        P /= P.sum(1, keepdims=True)
        c = P.argmax(1)
        k = np.flatnonzero(P.max(1) <= 0.5)
        if len(k):
            c[k] = (P[k] @ TAB.T).argmax(1)
        hidden_place = set(int(x) for x in tru)
        for i, place in enumerate(tru):
            known = 0
            unknown_hidden = 0
            unknown_other = 0
            for nb in (PV[place], NX[place]):
                if nb < 0:
                    continue
                if M[nb] > 0:
                    known += 1
                elif int(nb) in hidden_place:
                    unknown_hidden += 1
                else:
                    unknown_other += 1
            ocf = float(TAB[c[i], h[i]])
            right = bool(c[i] == h[i])
            if known == 2:
                buckets["both known"].append((right, ocf))
            elif known == 1:
                buckets["one known"].append((right, ocf))
            elif unknown_hidden:
                buckets["none, hidden neighbour"].append((right, ocf))
            elif unknown_other:
                buckets["none, unsure labelled"].append((right, ocf))
            else:
                buckets["none, other"].append((right, ocf))
    print(f"{name} {mouse}")
    for key, rows in buckets.items():
        if not rows:
            print(f"  {key}: n=0")
            continue
        r = np.array([a for a, b in rows])
        o = np.array([b for a, b in rows])
        print(f"  {key}: n={len(rows)} right {100*r.mean():.1f}% OCF {o.mean():.2f}")
print("done")
