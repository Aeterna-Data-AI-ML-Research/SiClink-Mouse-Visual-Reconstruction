"""EXP261, second look: where does the part of the response that one recording has for itself sit? Own covariance (repeats of one recording against each other) minus shared covariance (different recordings), whitened scale.
(1) by direction: how many directions hold it, how it looks over units and time. (2) does the average of the recording's own repeats, shrunk per direction, explain more of a new trial (repeat 3) than the average of all recordings?
usage: session2.py mouse"""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_encoder as E
m, N = sys.argv[1], 2748
Z = [np.load(f'/tmp/siclink260/f_{m}_{j}.npz')['tr'] for j in (1, 2, 3, 4)]
W = E.compute_whitener(np.concatenate([(f - f.mean(1, keepdims=True)).reshape(-1, f.shape[2])[::3] * (4 / 3)**.5 for f in Z]), alpha=.45)
Z = [(f @ W).astype('f8') for f in Z]
Z = [f - f.mean((0, 1)) for f in Z]
rng = np.random.default_rng(0)
half = rng.permutation(N) % 2                                        # directions from one half of the characters, sizes from the other


def covs(c):
    own, sh = 0., 0.
    for f in Z:
        s = f[c].sum(1)
        own = own + (s.T @ s - sum(f[c][:, k].T @ f[c][:, k] for k in range(4))) / 12 / c.sum() / 4
    A = [f[c].mean(1) for f in Z]
    for i in range(4):
        for j in range(4):
            if i != j:
                sh = sh + A[i].T @ A[j] / c.sum() / 12
    return own, (sh + sh.T) / 2


(o0, s0), (o1, s1) = covs(half == 0), covs(half == 1)
print(f'{m}: own {np.trace(o1):.1f}, shared {np.trace(s1):.1f}')
l, V = np.linalg.eigh(o0 - s0)
V = V[:, ::-1]
v = np.einsum('ij,ik,kj->j', V, o1 - s1, V)
q = np.einsum('ij,ik,kj->j', V, s1, V)
print(f'{m} own minus shared, directions from the other half: first 12 {v[:12].round(2)}; sums of the first 10 / 30 / 100 / 300 / all: {v[:10].sum():.2f} {v[:30].sum():.2f} {v[:100].sum():.2f} {v[:300].sum():.2f} {v.sum():.2f}; shared there {q[:10].sum():.2f} {q[:30].sum():.2f}')
back = np.linalg.pinv(W)                                             # whitened -> units x time
for k in range(3):
    p = (V[:, k] @ back).reshape(-1, 12)
    u = np.argsort(-(p**2).sum(1))[:4]
    print(f'   direction {k + 1}: units {u} hold {((p[u]**2).sum() / (p**2).sum()):.2f} of it, over time {np.sqrt((p**2).sum(0)).round(2)}')
