"""EXP262, research only (doubts of GLM 5.4). Labelled training trials only.
1. The order is the same in all recordings, so a place (character, pass) always has the same neighbours. Is what is left of a response (minus the usual response to the character in that recording) alike at the same place in other recordings?
   Compared with the same character at other places. A clear difference would give every place its own usual response.
2. Are the neurons of recording 6 (Task 4) the same cells as in recordings 1 to 4? Tuning over the 2,748 characters, every pair.      usage: sameplace.py mouse"""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
O, T, m, G, P = Path('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2'), Path('/tmp/siclink260'), sys.argv[1], 2748, 5
X = {j: np.load(T / f'f_{m}_{j}.npz')['tr'].astype('f4') for j in (1, 2, 3, 4, 6)}
Z = np.load(O / f'passes_t3_{m}.npz')
R = sum(np.einsum('gka,gkb->ab', q, q) / (G * 3) / 4 for q in (X[j] - X[j].mean(1, keepdims=True) for j in range(1, 5)))
S = np.cov(np.mean([X[j].mean(1) for j in range(1, 5)], 0).T) - R / 16
ev, V = eigh(S, R + 1e-3 * np.trace(R) / len(R) * np.eye(len(R)))
V, w = V[:, ::-1][:, :60], ev[::-1][:60].clip(0)
w = w / w.sum()
E, A = {}, {}
for j in range(1, 5):
    f = Z[f'post{j}']
    A[j] = np.where(f.max(2) > .8, f.argmax(2), -1)                                 # [character, repeat] -> pass
    y = X[j] @ V
    E[j] = (y - (y.sum(1, keepdims=True) - y) / 3) * .75**.5                          # noise of a trial against the three others, variance about 1
same, other = [], []
for a in range(1, 5):
    for b in range(a + 1, 5):
        for k in range(4):
            for q in range(4):
                ok = (A[a][:, k] >= 0) & (A[b][:, q] >= 0)
                p = E[a][:, k] * E[b][:, q]
                eq = ok & (A[a][:, k] == A[b][:, q])
                same.append(p[eq])
                other.append(p[ok & ~eq])
same, other = np.concatenate(same), np.concatenate(other)
d = same.mean(0) - other.mean(0)
se = (same.var(0) / len(same) + other.var(0) / len(other))**.5
print(f'{m} 1. share of the noise of a trial that repeats at the same place in another recording: {(w * d).sum():.2%} +- {((w * se)**2).sum()**.5:.2%} (weighted by what a direction tells; best 8 directions, %: {np.round(100 * d[:8], 1)}) | {len(same)} pairs at the same place, {len(other)} at other places')
c = lambda x: x.mean(1).reshape(G, -1, 12).mean(2)
st = lambda x: (x - x.mean(0)) / x.std(0).clip(1e-6)
old, new = st(np.mean([c(X[j]) for j in range(1, 5)], 0)), st(c(X[6]))
C = new.T @ old / G
half = [st(np.mean([c(X[j]) for j in s], 0)) for s in ((1, 2), (3, 4))]
own = np.diag(half[0].T @ half[1] / G)
N = np.sort(C, 1)
q = [10, 25, 50, 75, 90]
print(f'{m} 2. {len(C)} neurons of recording 6 against {C.shape[1]} older ones: best match {np.percentile(N[:, -1], q).round(2)}, second best {np.percentile(N[:, -2], q).round(2)} (10/25/50/75/90%)')
print(f'   the same cell in recordings 1+2 against 3+4: {np.percentile(own, q).round(2)}; clear matches (> .15 and .05 ahead of the second): {np.mean((N[:, -1] > .15) & (N[:, -1] - N[:, -2] > .05)):.0%}; best partners in rising order: {np.mean(np.diff(C.argmax(1)) > 0):.0%}')
