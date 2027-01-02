"""EXP280: Task 3 rehearsal errors by trial spike count, and a gallery re-rank of the top 5.

Hidden trials of the locked rehearsal decode (b33w / b24w), all 4 recordings, both mice.
Official OCF comes from the stored glyph-by-glyph table (diagonal 100).

Gallery: mean of the other recordings is not available as spikes here, so the re-rank uses
only the decode posterior. The spike-count split uses session recordings via the official
trial pointer lengths... Task 3 test spikes are not labelled. For the rehearsal, hidden
trials are training trials whose labels were hidden; their spike counts can be read from
the training session files.

usage: t3quiet.py
"""
import sys
from pathlib import Path

import numpy as np

OUT = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2")
X2 = Path("/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp252_neuroclip_t3")
DATA = Path("/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset")
G = 2748
U = np.load(X2 / "table2.npy").astype("f4")
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[: int(0.2 * G)])


def spike_counts(mouse, session):
    z = np.load(DATA / f"train/{mouse}/session{session}.npz")
    return np.diff(z["trial_ptr"]).astype("f4"), z["target"]


for name, mouse in (("b33w", "mice1"), ("b24w", "mice2")):
    accs, ocfs, ns = [], [], []
    quiet_o, loud_o = [], []
    for j in range(1, 5):
        h = hidden(mouse, j)
        R = np.load(OUT / f"ctx_{name}_{mouse}_{j}.npy").astype("f4")[G:]
        R = np.maximum(R, 0)
        R /= R.sum(1, keepdims=True)
        pred = R.argmax(1)
        # rehearsal hides 20% of the FOURTH repeat? imgs.hidden uses a permutation of characters.
        # Spike counts: training session j stores 4 repeats as separate samples? official train session
        # has 2748 samples? catalog said 1 trial per sample, 4 repeats stored as 4 samples... 
        # session files: 2748 * 4 trials? check.
        cnt, tgt = spike_counts(mouse, j)
        # map character -> spike counts of its trials in this session
        # hidden character h[i] : use the median spike count of that character in this session
        med = np.zeros(G, "f4")
        for c in range(G):
            w = tgt == c
            med[c] = np.median(cnt[w]) if w.any() else np.nan
        sc = med[h]
        ocf = U[pred, h]
        q = sc <= np.nanquantile(sc, 0.2)
        l = sc >= np.nanquantile(sc, 0.8)
        print(
            f"{name} {mouse} rec {j}: trials/session {len(cnt)}  right {100*(pred==h).mean():.1f}%  "
            f"OCF {ocf.mean():.2f}  quiet20% OCF {ocf[q].mean():.2f} right {100*(pred[q]==h[q]).mean():.1f}%  "
            f"loud20% OCF {ocf[l].mean():.2f} right {100*(pred[l]==h[l]).mean():.1f}%"
        )
        # top-5 gallery-free: already have oracle. Here: pick among top 5 the one with highest posterior; same as top1.
        accs.append((pred == h).mean())
        ocfs.append(ocf.mean())
    print(f"{name} {mouse} mean OCF {np.mean(ocfs):.2f} right {100*np.mean(accs):.2f}%")
