"""EXP262: how simple are the new Task 4 shapes? Plain properties of a picture (ink, height, width, ink per quarter, number of separate parts) regressed on the response, learned on the training
characters, read off for the check characters (never used) and for the real shapes. A DIAGNOSIS on this computer: nothing goes back into a model, weight or drawing.   usage: simple.py mouse"""
import sys
import numpy as np
from pathlib import Path
from scipy import ndimage
T = Path('/tmp/siclink260')
m = sys.argv[1]
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz')
W = e['W'].astype('f4')
tr, te = f['tr'].astype('f4') @ W, f['te'].astype('f4') @ W
c = tr.mean((0, 1))
img = np.load(T / 'pool.npz')['images'][:2748] >= 128
rows, cols = img.any(2), img.any(1)
props = {'ink (share of white pixels)': img.mean((1, 2)), 'height in pixels': rows.sum(1).astype('f4'), 'width in pixels': cols.sum(1).astype('f4'),
         'separate parts': np.array([ndimage.label(x, np.ones((3, 3)))[1] for x in img], 'f4'),
         'ink in the left half': img[:, :, :32].mean((1, 2)), 'ink in the right half': img[:, :, 32:].mean((1, 2)), 'ink in the upper half': img[:, :32].mean((1, 2)), 'ink in the lower half': img[:, 32:].mean((1, 2)),
         'ink in the middle (rows and columns 20 to 43)': img[:, 20:44, 20:44].mean((1, 2))}
held = e['held']
fit = np.setdiff1d(np.arange(2748), held)
rng = np.random.default_rng(0)
# the same noise for all: 5 repeats (the real shapes cut to 5 of their 20, averaged over 4 disjoint cuts)
X = tr.mean(1) - c
U, s, Vt = np.linalg.svd(X[fit], full_matrices=False)
k = 300
A = X @ Vt[:k].T
cuts = [te[:, i * 5:(i + 1) * 5].mean(1) - c for i in range(4)]
print(f'{m}: property | held-out correlation on the check characters | training characters: mean, 5% and 95% point (true) | check characters as read from the response: mean, 5%, 95% | real shapes as read: mean, 5%, 95% | difference in standard deviations of the read values')
for name, y in props.items():
    best = None
    for lam in (10, 30, 100, 300, 1000):
        w = np.linalg.solve(A[fit].T @ A[fit] + lam * np.eye(k, dtype='f4'), A[fit].T @ (y[fit] - y[fit].mean()))
        r = np.corrcoef(A[held] @ w, y[held])[0, 1]
        if best is None or r > best[0]:
            best = (r, lam, w)
    r, lam, w = best
    pc = A[held] @ w + y[fit].mean()
    pr = np.concatenate([(q @ Vt[:k].T) @ w + y[fit].mean() for q in cuts])
    q = lambda v: f'{v.mean():.3f}, {np.quantile(v, .05):.3f}, {np.quantile(v, .95):.3f}'
    print(f'   {name:46s} | {r:.2f} | {q(y)} | {q(pc)} | {q(pr)} | {(pr.mean() - pc.mean()) / pc.std():+.2f}, spread ratio {pr.std() / pc.std():.2f}')
