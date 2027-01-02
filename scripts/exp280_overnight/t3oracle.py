"""EXP280: Task 3 remaining hole on the locked rehearsal decode (b33w / b24w).

Hidden trials of the rehearsal, official OCF table between the 2,748 training pictures.
Reports top-1 OCF, oracle among the k likeliest characters, and the share named right.
Full hidden set: 4 recordings x 549 trials per mouse. No n-subsample.

usage: t3oracle.py
"""
import sys
from pathlib import Path

import numpy as np

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
X2 = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3")
G = 2748
U = np.load(X2 / "table2.npy").astype("f4")
print("table", U.shape, "diag", float(U.diagonal().mean()), "off", float(U[0, 1:].mean()))

hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])

for name, mouse in (("b33w", "mice1"), ("b24w", "mice2")):
    rows = []
    for j in range(1, 5):
        h = hidden(mouse, j)
        R = np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy").astype("f4")[G:]
        assert R.shape == (len(h), G), (name, mouse, j, R.shape, len(h))
        R = np.maximum(R, 0)
        R /= R.sum(1, keepdims=True)
        order = np.argsort(-R, 1)
        top1 = order[:, 0]
        ocf1 = U[top1, h]
        rec = {
            "n": len(h),
            "acc": float((top1 == h).mean()),
            "ocf1": float(ocf1.mean()),
            "cert": float(R.max(1).mean()),
        }
        for k in (2, 5, 20):
            oracle = U[order[:, :k], h[:, None]].max(1)
            rec[f"oracle{k}"] = float(oracle.mean())
            rec[f"in{k}"] = float((order[:, :k] == h[:, None]).any(1).mean())
        # expected OCF of the posterior (the MBR character)
        mbr = (R @ U.T).argmax(1)
        rec["mbr"] = float(U[mbr, h].mean())
        rec["mbr_acc"] = float((mbr == h).mean())
        rows.append(rec)
        print(
            f"{name} {mouse} rec {j}: n={rec['n']} right {100*rec['acc']:.1f}%  top1 OCF {rec['ocf1']:.2f}  "
            f"MBR {rec['mbr']:.2f}  oracle@2 {rec['oracle2']:.2f} (in {100*rec['in2']:.1f}%)  "
            f"oracle@5 {rec['oracle5']:.2f} (in {100*rec['in5']:.1f}%)  oracle@20 {rec['oracle20']:.2f}"
        )
    def avg(k):
        return float(np.mean([r[k] for r in rows]))
    print(
        f"{name} {mouse} MEAN: right {100*avg('acc'):.2f}%  top1 OCF {avg('ocf1'):.2f}  MBR {avg('mbr'):.2f}  "
        f"oracle@2 {avg('oracle2'):.2f}  oracle@5 {avg('oracle5'):.2f}  oracle@20 {avg('oracle20'):.2f}  "
        f"hole vs oracle@5 {avg('oracle5')-avg('mbr'):+.2f}"
    )
