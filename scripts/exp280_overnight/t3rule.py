"""EXP280: Task 3 answer rule on the locked rehearsal posteriors.

Live rule: likeliest character if its certainty is above 0.5, otherwise the
character with the best expected official score. Threshold chosen on recordings
1-2 and judged on recordings 3-4. Also always-argmax and always-expected-score.
Official OCF table, full hidden set, both mice.

usage: t3rule.py
"""
from pathlib import Path

import numpy as np

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
TAB = np.load("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3/table2.npy").astype("f4")
G = 2748
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])


def scores(P, h, thr):
    P = np.maximum(P.astype("f4"), 0)
    P /= P.sum(1, keepdims=True)
    c = P.argmax(1)
    if thr is None:
        c = (P @ TAB.T).argmax(1)
    elif thr < 9:
        k = np.flatnonzero(P.max(1) <= thr)
        if len(k):
            c[k] = (P[k] @ TAB.T).argmax(1)
    return TAB[c, h]


for name, mouse in (("b33w", "mice1"), ("b24w", "mice2")):
    pack = {}
    for j in range(1, 5):
        h = hidden(mouse, j)
        P = np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy")[G:]
        pack[j] = (P, h)
        live = scores(P, h, 0.5)
        print(
            f"{name} {mouse} rec {j}: live {live.mean():.2f}  argmax {scores(P, h, 9).mean():.2f}  "
            f"expected {scores(P, h, None).mean():.2f}",
            flush=True,
        )
        for thr in (0.3, 0.4, 0.6, 0.7, 0.8, 0.9):
            s = scores(P, h, thr)
            print(f"   thr {thr:.1f}: {s.mean():.2f} delta {s.mean()-live.mean():+.2f}")
    best_thr, best = 0.5, -1e9
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, None):
        m = float(np.mean([scores(*pack[j], thr).mean() for j in (1, 2)]))
        if m > best:
            best, best_thr = m, thr
    base = np.concatenate([scores(*pack[j], 0.5) for j in (3, 4)])
    alt = np.concatenate([scores(*pack[j], best_thr) for j in (3, 4)])
    d = alt - base
    print(
        f"{name} {mouse} HELD: rule {best_thr} chosen on rec 1-2 ({best:.2f}); "
        f"rec 3-4 live {base.mean():.2f} new {alt.mean():.2f} delta {d.mean():+.2f} +- {d.std(ddof=1)/np.sqrt(len(d)):.2f}"
    )
print("done")
