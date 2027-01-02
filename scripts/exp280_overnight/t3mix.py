"""EXP280: average the two best stored Task 3 rehearsal posteriors and score the live rule.

Live: mice1 b33w, mice2 b24w. Partner: the next best stored rehearsal posterior
(b32w / b23w). Mix weight chosen on recordings 1-2, judged on recordings 3-4.
Official OCF table, full hidden set.

usage: t3mix.py
"""
from pathlib import Path

import numpy as np

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
TAB = np.load("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3/table2.npy").astype("f4")
G = 2748
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])


def norm(P):
    P = np.maximum(P.astype("f4"), 0)
    P /= np.maximum(P.sum(1, keepdims=True), 1e-12)
    return P


def choose(P, h):
    c = P.argmax(1)
    k = np.flatnonzero(P.max(1) <= 0.5)
    if len(k):
        c[k] = (P[k] @ TAB.T).argmax(1)
    return TAB[c, h], c == h


for mouse, a, b in (("mice1", "b33w", "b32w"), ("mice2", "b24w", "b23w")):
    store = {}
    for j in range(1, 5):
        h = hidden(mouse, j)
        Pa = norm(np.load(OUT / f"ctx_{a}_{mouse}_{j}.npy")[G:])
        Pb = norm(np.load(OUT / f"ctx_{b}_{mouse}_{j}.npy")[G:])
        store[j] = (h, Pa, Pb)
        sa, ra = choose(Pa, h)
        sb, rb = choose(Pb, h)
        print(f"{mouse} rec {j}: {a} {sa.mean():.2f} ({100*ra.mean():.1f}%)  {b} {sb.mean():.2f} ({100*rb.mean():.1f}%)", flush=True)
        for w in (0.25, 0.5, 0.75):
            sm, rm = choose(norm((1 - w) * Pa + w * Pb), h)
            print(f"   w={w:g} toward {b}: {sm.mean():.2f} delta {sm.mean()-sa.mean():+.2f}")
    best_w, best = 0.0, -1e9
    for w in (0.0, 0.25, 0.5, 0.75):
        s = []
        for j in (1, 2):
            h, Pa, Pb = store[j]
            s.append(choose(norm((1 - w) * Pa + w * Pb), h)[0].mean())
        m = float(np.mean(s))
        if m > best:
            best, best_w = m, w
    base, mix = [], []
    for j in (3, 4):
        h, Pa, Pb = store[j]
        base.append(choose(Pa, h)[0])
        mix.append(choose(norm((1 - best_w) * Pa + best_w * Pb), h)[0])
    base, mix = np.concatenate(base), np.concatenate(mix)
    d = mix - base
    print(
        f"{mouse} HELD: w={best_w:g} chosen on rec 1-2 ({best:.2f}); "
        f"rec 3-4 live {base.mean():.2f} mix {mix.mean():.2f} delta {d.mean():+.2f} +- {d.std(ddof=1)/np.sqrt(len(d)):.2f}"
    )
print("done")
