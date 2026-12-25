"""EXP260: which kernel predicts the responses to unseen characters best? Linear kernels as in ridge.py, Gaussian kernels on the same features, and averages with the network of enc.py (10 passes).
Only the 2,748 training characters are used; the last column is measured on the characters never used for any fit.        usage: kern.py mouse recording"""
import sys
import time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_encoder as E
from scipy.ndimage import gaussian_filter
T, t0 = Path('/tmp/siclink260'), time.time()
m, j = sys.argv[1], int(sys.argv[2])
Y = np.load(T / f'f_{m}_{j}.npz')['tr']
N, K, D = Y.shape
W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(K / (K - 1)), alpha=.45)
Z = (Y @ W).astype('f8')
v = np.load(T / 'vis0.npz')
img = np.load(T / 'pool.npz')['images'][:N]
F = {'a': v['a'][:N], 'b': v['b'][:N], 'c': v['c'][:N], 'p': np.stack([gaussian_filter(x.astype('f4') / 255, 1.5)[1::3, 1::3].ravel() for x in img])}
te = np.random.default_rng(9).permutation(N)[:N // 8]
tr = np.setdiff1d(np.arange(N), te)
C = Z[tr] - Z[tr].mean((0, 1))
S = (np.einsum('nki,nlj->ij', C, C, optimize=True) - np.einsum('nki,nkj->ij', C, C, optimize=True)) / (len(tr) * K * (K - 1))
V = np.linalg.eigh((S + S.T) / 2)[1][:, ::-1][:, :400]
Z = Z @ V
A = Z.mean(1)
noise = ((Z - A[:, None])**2).sum((0, 1)) / (N * (K - 1)) / K
G = {}
for k, f in F.items():
    f = (f - f.mean(0)).astype('f8')
    if k in 'ap':
        f /= f.std(0).clip(1e-3)
    f /= np.sqrt((f**2).sum(1).mean())
    g = f @ f.T
    G[k] = g
    q = np.diag(g)[:, None] + np.diag(g)[None] - 2 * g
    for s in (.5, 1., 2.):
        G[f'{k}~{s}'] = np.exp(-q / (2 * s))
LAM = np.geomspace(.003, 1000, 18)
fold = np.random.default_rng(5).permutation(len(tr)) % 6


def share(a, b, c):
    return 1 - (((a - b)**2).sum() - noise.sum() * len(a)) / (((a - c)**2).sum() - noise.sum() * len(a))


def paths(Kaa, Kba, y):
    l, Q = np.linalg.eigh(Kaa)
    q, r = Kba @ Q, Q.T @ y
    return [(q / (l + x)) @ r for x in LAM]


def test(names):
    Km = sum(G[k] for k in names) / len(names)
    o = np.zeros((len(LAM), len(tr), A.shape[1]), 'f4')
    for f in range(6):
        a, b = tr[fold != f], fold == f
        mu = A[a].mean(0)
        o[:, b] = np.stack([mu + p for p in paths(Km[np.ix_(a, a)], Km[np.ix_(tr[b], a)], A[a] - mu)])
    pick = ((o - A[tr][None])**2).sum(1).argmin(0)
    r = share(A[tr], np.take_along_axis(o, pick[None, None], 0)[0], A[tr].mean(0))
    mu = A[tr].mean(0)
    h = np.stack(paths(Km[np.ix_(tr, tr)], Km[np.ix_(te, tr)], A[tr] - mu))
    h = mu + np.take_along_axis(h, pick[None, None], 0)[0]
    return r, share(A[te], h, mu), h


H = {}
for n in ('a', 'b', 'abc', ('a~0.5',), ('a~1.0',), ('a~2.0',), ('b~0.5',), ('b~1.0',), ('b~2.0',), ('a~1.0', 'b~1.0', 'c~1.0'), ('a~2.0', 'b~2.0', 'c~2.0'), ('a~2.0', 'b~2.0', 'c~2.0', 'p~2.0')):
    r = test(tuple(n))
    H['+'.join(n)] = r
    print(f"{m} {j} {'+'.join(n):28s} folds {r[0]:.4f}   never used {r[1]:.4f} | {time.time() - t0:.0f}s", flush=True)
b = max(H, key=lambda k: H[k][0])
e = T / f'e_{m}_{j}_e10.npz'
if e.exists():
    q = np.load(e)['pred'][te] @ W @ V
    mu = A[tr].mean(0)
    print(f'{m} {j} best {b}; network alone {share(A[te], q, mu):.4f}; averages', [round(float(share(A[te], w * q + (1 - w) * H[b][2], mu)), 4) for w in (.2, .35, .5)])
