"""EXP259: do the networks favour the places they were trained on?     usage: knownlook.py mouse tag"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
from nce import OUT
G = 2748
m, tag = sys.argv[1:3]
Z, O = np.load(OUT / f'known_{tag}_{m}.npz'), np.load(OUT / f'passes_n1h_{m}.npz')
A = {k: [] for k in ('trained on', 'left out')}
low = []
for j in range(1, 5):
    L, post, un, at = Z[f'll{j}'], O[f'post{j}'], Z[f'unseen{j}'], Z[f'at{j}'].reshape(5, G)
    ok = np.isfinite(L[..., 0])
    f, k = post.max(2), post.argmax(2)
    placed = ok & (at[k, np.arange(G)[:, None]] == 4 * np.arange(G)[:, None] + np.arange(4))
    own = np.take_along_axis(L, k[..., None], 2)[..., 0]
    oth = np.where(np.arange(5) == k[..., None], -np.inf, L).max(2)
    mar = own - oth
    for n, q in (('trained on', placed & ~un & (f > .97)), ('left out', placed & un & (f > .97))):
        A[n].append(mar[q])
    for lo, hi in ((0, .6), (.6, .9), (.9, .97), (.97, 1.01)):
        q = ok & (f >= lo) & (f < hi)
        low.append((lo, q.sum(), (mar[q] > 0).sum(), mar[q].sum(), (mar[q] < -5).sum()))
for n, v in A.items():
    v = np.concatenate(v)
    print(f'{m} {tag} sure passes, {n}: {len(v)} trials, own place ahead of the best other by {np.mean(v):.2f} nats (median {np.median(v):.2f}), first in {(v > 0).mean():.3f}, behind by more than 5 in {(v < -5).mean():.4f}')
low = np.array(low)
for lo in (0, .6, .9, .97):
    q = low[low[:, 0] == lo][:, 1:].sum(0)
    print(f'   old belief from {lo}: {int(q[0])} trials, network agrees {q[1] / q[0]:.3f}, mean margin {q[2] / q[0]:.2f}, strongly against {int(q[3])}')
