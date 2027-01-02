"""EXP280: where the locked Task 3 rehearsal still loses official OCF.

Live rule of pack7 on b33w / b24w, full hidden set, both mice.
Splits: certainty, whether the true character is in the top 5, and the official
score of wrong answers. Also the score if every trial whose true character is
already in the top 5 were named right (an upper bound, not a method).

usage: t3where.py
"""
from pathlib import Path

import numpy as np

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
TAB = np.load("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3/table2.npy").astype("f4")
G = 2748
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])

for name, mouse in (("b33w", "mice1"), ("b24w", "mice2")):
    rows = []
    for j in range(1, 5):
        h = hidden(mouse, j)
        P = np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy").astype("f4")[G:]
        P = np.maximum(P, 0)
        P /= P.sum(1, keepdims=True)
        c = P.argmax(1)
        k = np.flatnonzero(P.max(1) <= 0.5)
        if len(k):
            c[k] = (P[k] @ TAB.T).argmax(1)
        order = np.argsort(-P, 1)
        in5 = (order[:, :5] == h[:, None]).any(1)
        ocf = TAB[c, h]
        wrong = c != h
        rows.append(
            dict(
                ocf=ocf,
                right=c == h,
                cert=P.max(1),
                in5=in5,
                wrong_ocf=ocf[wrong],
                mbr_flip=((P.argmax(1) != c) & (c == h)),
            )
        )
        print(
            f"{name} {mouse} rec {j}: OCF {ocf.mean():.2f} right {100*(c==h).mean():.1f}%  "
            f"in top5 {100*in5.mean():.1f}%  wrong-answer OCF {ocf[wrong].mean():.2f}  "
            f"OCF if top5 hits named right {np.where(in5, 100.0, ocf).mean():.2f}",
            flush=True,
        )
    ocf = np.concatenate([r["ocf"] for r in rows])
    right = np.concatenate([r["right"] for r in rows])
    cert = np.concatenate([r["cert"] for r in rows])
    in5 = np.concatenate([r["in5"] for r in rows])
    print(
        f"{name} {mouse} ALL: n={len(ocf)} OCF {ocf.mean():.2f} right {100*right.mean():.1f}%  "
        f"wrong-answer OCF {ocf[~right].mean():.2f}  "
        f"top5 ceiling {np.where(in5, 100.0, ocf).mean():.2f}"
    )
    for a, b in ((0, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 1.01)):
        q = (cert >= a) & (cert < b)
        print(
            f"   cert {a:.1f}-{b:.1f}: share {q.mean():.2f}  OCF {ocf[q].mean():.2f}  "
            f"right {100*right[q].mean():.1f}%  in5 {100*in5[q].mean():.1f}%"
        )
print("done")
