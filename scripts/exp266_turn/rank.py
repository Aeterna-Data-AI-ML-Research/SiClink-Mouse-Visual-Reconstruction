"""EXP266: how many independent directions does the signal of the 300 new shapes have, against 300 training characters? Cross-validated principal components in the whitened response space (model-free):
directions from one half of the repeats, signal along them from the cross-covariance with the other half (trial noise drops out). Printed: number of directions that hold 50 / 80 / 90% of the signal, and the
participation ratio. Same numbers of repeats (2 against 3) for both; the new shapes also with 10 against 10. A DIAGNOSIS on this computer.      usage: rank.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T
m = sys.argv[1]; rng = np.random.default_rng(4)
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz'); W = e['W']
tr, te = f['tr'].astype('f4') @ W, f['te'].astype('f4') @ W
ink = (np.load(T / 'pool.npz')['images'][:2748] >= 128).mean((1, 2))


def cv(a, b, name):
    a, b = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(a, full_matrices=False)                       # directions of half 1
    sig = ((a @ vt.T) * (b @ vt.T)).sum(0) / (len(a) - 1)                    # cross-validated signal along each
    a2, b2 = b, a; u2, s2, vt2 = np.linalg.svd(a2, full_matrices=False); sig = (sig + ((a2 @ vt2.T) * (b2 @ vt2.T)).sum(0) / (len(a) - 1)) / 2
    tot = sig.sum(); c = np.cumsum(sig) / tot; top = sig[:150].clip(0)
    print(f'   {name:52s} signal {tot:6.1f} | directions for 50 / 80 / 90%: {int(np.argmax(c >= .5)) + 1:3d} / {int(np.argmax(c >= .8)) + 1:3d} / {int(np.argmax(c >= .9)) + 1:3d} | participation ratio {top.sum()**2 / (top**2).sum():5.1f} | first five shares ' + ' '.join(f'{x / tot:.3f}' for x in sig[:5]), flush=True)


print(m)
cv(te[:, :10].mean(1), te[:, 10:].mean(1), 'NEW SHAPES, 10 against 10 repeats')
for s in range(3):
    p = rng.permutation(20); cv(te[:, p[:2]].mean(1), te[:, p[2:5]].mean(1), f'NEW SHAPES, 2 against 3 repeats ({s})')
for s in range(3):
    i = rng.choice(2748, 300, replace=False); p = rng.permutation(5); cv(tr[i][:, p[:2]].mean(1), tr[i][:, p[2:]].mean(1), f'training characters, 300 at random, 2 against 3 ({s})')
lo = np.argsort(ink)[:916]; i = rng.choice(lo, 300, replace=False); cv(tr[i][:, :2].mean(1), tr[i][:, 2:].mean(1), 'training characters, lightest third, 2 against 3')
