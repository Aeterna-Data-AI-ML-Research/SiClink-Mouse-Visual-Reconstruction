"""EXP262: what do the groups of new shapes share? A plain regression from the response to the pixels (learned on the training characters only) is averaged over each group: parts that the
members share stay sharp, parts that differ blur. A DIAGNOSIS on this computer: nothing goes back into a model, weight or drawing.   usage: design4.py mouse final.npz out.png [distance=.5]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.cluster.hierarchy import linkage, fcluster
T = Path('/tmp/siclink260')
m, thr = sys.argv[1], float(sys.argv[4]) if len(sys.argv) > 4 else .5
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz')
W = e['W'].astype('f4')
tr, te = f['tr'].astype('f4') @ W, f['te'].astype('f4') @ W
c = tr.mean((0, 1))
img = np.load(T / 'pool.npz')['images'][:2748].astype('f4') / 255
X, Q = tr.mean(1) - c, te.mean(1) - c
# ridge on the 400 broadest directions, strength by a held-out eighth
U, s, Vt = np.linalg.svd(X, full_matrices=False)
k = 400
A, B = X @ Vt[:k].T, Q @ Vt[:k].T
mu = img.mean(0)
rng = np.random.default_rng(0)
ho = rng.permutation(2748)[:343]
fit = np.setdiff1d(np.arange(2748), ho)
best = None
for lam in (30, 100, 300, 1000, 3000):
    w = np.linalg.solve(A[fit].T @ A[fit] + lam * np.eye(k, dtype='f4'), A[fit].T @ (img[fit].reshape(len(fit), -1) - mu.ravel()))
    p = A[ho] @ w + mu.ravel()
    r = np.mean([np.corrcoef(p[i], img[ho[i]].ravel())[0, 1] for i in range(len(ho))])
    print(f'   ridge {lam}: correlation of the regression picture with the true picture on 343 held-out characters {r:.3f}')
    if best is None or r > best[0]:
        best = (r, lam)
lam = best[1]
w = np.linalg.solve(A.T @ A + lam * np.eye(k, dtype='f4'), A.T @ (img.reshape(2748, -1) - mu.ravel()))
R = (B @ w + mu.ravel()).reshape(-1, 64, 64)
np.save(f'/tmp/siclink262/ridge_{m}.npy', R.astype('f4'))
a, b = te[:, :10].mean(1) - c, te[:, 10:].mean(1) - c
a, b = a - a.mean(0), b - b.mean(0)
G = (a @ b.T + b @ a.T) / 2
p = np.clip(np.diag(G), np.median(np.diag(G)) * .3, None)
C = G / np.sqrt(p[:, None] * p[None])
D = 1 - np.clip(C, -1, 1)
np.fill_diagonal(D, 0)
lab = fcluster(linkage(D[np.triu_indices(300, 1)], 'average'), thr, 'distance')
np.save(f'/tmp/siclink262/design_lab_{m}.npy', lab)
big = [g for g in np.argsort(-np.bincount(lab)) if np.bincount(lab)[g] >= 4][:16]
dr = np.load(sys.argv[2])['images'].astype('f4') / 255
g8 = lambda x: np.uint8(np.clip(x, 0, 1) * 255)
sheet = np.zeros((len(big) * 68, 20 * 68), 'uint8')
for r_, g in enumerate(big):
    mem = np.flatnonzero(lab == g)
    put = lambda q, x: sheet.__setitem__((slice(r_ * 68 + 2, r_ * 68 + 66), slice(q * 68 + 2, q * 68 + 66)), g8(x))
    put(0, (R[mem].mean(0) - .05) * 2.2)                                # group mean of the regression pictures
    put(1, dr[mem].mean(0) * 1.5)                                     # group mean of our drawings
    for q, i in enumerate(mem[:9]):
        put(2 + q, (R[i] - .05) * 2.2)
    for q, i in enumerate(mem[:9]):
        put(11 + q, dr[i])
    print(f'   group {r_ + 1}: {len(mem)} shapes')
Image.fromarray(sheet).resize((20 * 68 * 2, len(big) * 68 * 2), Image.BILINEAR).save(sys.argv[3])
print('   sheet: column 1 group mean of the regression pictures, 2 group mean of our drawings, 3-11 regression pictures of members, 12-20 our drawings of the same members')
