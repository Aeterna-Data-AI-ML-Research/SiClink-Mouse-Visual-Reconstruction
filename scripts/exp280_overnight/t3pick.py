"""EXP280: can a recording use a different stored Task 3 posterior than the live one?

Live posteriors: mice1 b33w, mice2 b24w, pack7 rule, official OCF table.
For each mouse the replacement name is chosen on recordings 1-2 and judged on
recordings 3-4. Full hidden set, no subsample.

usage: t3pick.py
"""
from pathlib import Path

import numpy as np

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
TAB = np.load("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3/table2.npy").astype("f4")
G = 2748
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])
LIVE = {"mice1": "b33w", "mice2": "b24w"}


def live_ocf(P, h):
    P = np.maximum(P.astype("f4"), 0)
    P /= np.maximum(P.sum(1, keepdims=True), 1e-12)
    c = P.argmax(1)
    k = np.flatnonzero(P.max(1) <= 0.5)
    if len(k):
        c[k] = (P[k] @ TAB.T).argmax(1)
    return TAB[c, h]


def names_for(mouse):
    out = []
    for p in OUT.glob(f"ctx_*_{mouse}_1.npy"):
        name = p.name[4 : -len(f"_{mouse}_1.npy")]
        ok = True
        for j in range(1, 5):
            f = OUT / f"ctx_{name}_{mouse}_{j}.npy"
            if not f.exists():
                ok = False
                break
            if np.load(f, mmap_mode="r").shape[0] != G + int(0.2 * G):
                ok = False
                break
        if ok:
            out.append(name)
    return sorted(out)


for mouse in ("mice1", "mice2"):
    live = LIVE[mouse]
    table = {}
    for name in names_for(mouse):
        scores = []
        for j in range(1, 5):
            h = hidden(mouse, j)
            P = np.asarray(np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy", mmap_mode="r")[G:])
            scores.append(live_ocf(P, h))
        table[name] = scores
        print(f"{mouse} {name}: " + " ".join(f"{s.mean():.2f}" for s in scores), flush=True)
    base = table[live]
    # choose one name per recording from rec 1-2 only, then apply the same name rule:
    # the name with the best mean on rec 1-2 is used for rec 3-4.
    pick = max(table, key=lambda n: np.mean([table[n][0].mean(), table[n][1].mean()]))
    held_live = np.concatenate(base[2:])
    held_new = np.concatenate(table[pick][2:])
    d = held_new - held_live
    print(
        f"{mouse} HELD: pick {pick} from rec 1-2; rec 3-4 live {held_live.mean():.2f} "
        f"new {held_new.mean():.2f} delta {d.mean():+.2f} +- {d.std(ddof=1) / len(d) ** 0.5:.2f}",
        flush=True,
    )
print("done")
