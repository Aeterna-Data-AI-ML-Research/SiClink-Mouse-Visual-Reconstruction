"""EXP261, third look: is the recording's own part carried by all pairs of repeats a little, or by a few pairs a lot? Inner products of repeats of one character in one recording, in the directions without a common response,
against pairs of different characters. Also by unit: which units and which rate.       usage: session3.py mouse"""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_encoder as E
m, N = sys.argv[1], 2748
Z = [np.load(f'/tmp/siclink260/f_{m}_{j}.npz')['tr'] for j in (1, 2, 3, 4)]
W = E.compute_whitener(np.concatenate([(f - f.mean(1, keepdims=True)).reshape(-1, f.shape[2])[::3] * (4 / 3)**.5 for f in Z]), alpha=.45)
X = [(f @ W).astype('f4') for f in Z]
X = [f - f.mean((0, 1)) for f in X]
A = sum(f.sum(1) for f in X) / 16
V = np.linalg.eigh(np.cov(A.T))[1][:, ::-1][:, 100:]                  # leave out the 100 strongest common directions
rng = np.random.default_rng(0)
for j, f in enumerate(X):
    y = f @ V
    same = np.concatenate([(y[:, i] * y[:, k]).sum(1) for i in range(4) for k in range(i)])
    p = rng.permutation(N)
    diff = np.concatenate([(y[:, i] * y[p, k]).sum(1) for i in range(4) for k in range(i)])
    e = np.sqrt(np.concatenate([(y[:, i]**2).sum(1) * (y[:, k]**2).sum(1) for i in range(4) for k in range(i)]))
    c = same / e
    top = np.sort(same)[::-1]
    print(f'{m} recording {j + 1}: same character mean {same.mean():.2f} (error {same.std() / len(same)**.5:.2f}, spread {same.std():.0f}), different characters {diff.mean():.2f} (spread {diff.std():.0f}); '
          f'without the 1% largest {top[len(top) // 100:].mean():.2f}; median {np.median(same):.2f} / {np.median(diff):.2f}; largest cosines {np.sort(c)[::-1][:5].round(2)}; share above .5: {(c > .5).mean():.5f}', flush=True)
