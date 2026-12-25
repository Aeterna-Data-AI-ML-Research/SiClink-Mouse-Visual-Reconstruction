"""EXP260: image -> response by ridge regression on the features of the vision model (visf.py) and on blurred pixels. Replaces enc.py, which learned the training characters by heart.
Kernel = weighted sum of standardized linear kernels, weights and ridge chosen by the error on characters left out (6 folds inside the characters that are not held out).
One eighth of the characters (the same as in enc.py) is never used, for an honest figure and for the error model of dec.py; the final predictions use all others.
writes /tmp/siclink260/e_{mouse}_{recording}{tag}.npz in the format of enc.py       usage: ridge.py mouse recording [tag=_r] [vis=vis0] [net=]      net=n0: also average half and half with the predictions of core.py"""
import itertools
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_encoder as E
T, t0 = Path('/tmp/siclink260'), time.time()
m, j = sys.argv[1], int(sys.argv[2])
arg = dict(a.split('=') for a in sys.argv[3:])
tag = arg.get('tag', '_r')
Y = np.load(T / f'f_{m}_{j}.npz')['tr']
N, K, D = Y.shape
W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(K / (K - 1)), alpha=.45)
Z = (Y @ W).astype('f8')
A = Z.mean(1)
noise = ((Z - A[:, None])**2).sum((0, 1)) / (N * (K - 1)) / K
v = np.load(T / f"{arg.get('vis', 'vis0')}.npz")
img = np.load(T / 'pool.npz')['images']
px = np.stack([gaussian_filter(x.astype('f4') / 255, 1.5)[1::3, 1::3].ravel() for x in img])
F = {'responses': v['a'], 'coarse maps': v['b'], 'fine maps': v['c'], 'pixels': px}
te = np.random.default_rng(9).permutation(N)[:N // 8]
tr = np.setdiff1d(np.arange(N), te)
for k, f in F.items():
    f = f - f[:N].mean(0)
    if k in ('responses', 'pixels'):
        f = f / f[:N].std(0).clip(1e-3)
    F[k] = f / np.sqrt((f[:N]**2).sum(1).mean())
G = {k: (f[:N] @ f[:N].T).astype('f8') for k, f in F.items()}
fold = np.random.default_rng(5).permutation(len(tr)) % 6


LAM = np.geomspace(.05, 1000, 16)
# directions: whitened responses turned so that the repeatable part (products of different repeats) is sorted; every direction gets its own ridge
C = Z[tr] - Z[tr].mean((0, 1))
S = (np.einsum('nki,nlj->ij', C, C, optimize=True) - np.einsum('nki,nkj->ij', C, C, optimize=True)) / (len(tr) * K * (K - 1))
ev, V = np.linalg.eigh((S + S.T) / 2)
V = V[:, ::-1]
A, noise = A @ V, ((Z @ V - (A @ V)[:, None])**2).sum((0, 1)) / (N * (K - 1)) / K


def share(a, b):
    c = A[tr].mean(0)
    return 1 - (((a - b)**2).sum() - noise.sum() * len(a)) / (((a - c)**2).sum() - noise.sum() * len(a))


def paths(Kaa, Kba, y):
    """predictions for every ridge: [ridge, b, D]"""
    l, Q = np.linalg.eigh(Kaa)
    q, r = Kba @ Q, Q.T @ y
    return [(q / (l + x)) @ r for x in LAM]


def cv(w):
    Km = sum(x * G[k] for x, k in zip(w, G)) / sum(w)
    err = np.zeros((len(LAM), D))
    o = np.zeros((len(LAM), len(tr), D), 'f4')
    for f in range(6):
        a, b = tr[fold != f], fold == f
        mu = A[a].mean(0)
        for i, p in enumerate(paths(Km[np.ix_(a, a)], Km[np.ix_(tr[b], a)], A[a] - mu)):
            o[i, b] = mu + p
    err = np.stack([((o[i] - A[tr])**2).sum(0) for i in range(len(LAM))])
    pick = err.argmin(0)
    return share(A[tr], np.take_along_axis(o, pick[None, None], 0)[0]), pick


best = None
for w in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1), (1, 1, 0, 0), (3, 1, 0, 0), (1, 1, 1, 0), (2, 1, 1, 1)):
    r, pick = cv(w)
    print(f'{m} {j} weights {w}: share explained {r:.3f}, ridge of the first 5 directions {LAM[pick[:5]].round(1)}, middle one {np.median(LAM[pick]):.0f} | {time.time() - t0:.0f}s', flush=True)
    best = (r, w, pick) if best is None or r > best[0] else best
_, w, pick = best
Km = sum(x * G[k] for x, k in zip(w, G)) / sum(w)
mu = A[tr].mean(0)
l, Q = np.linalg.eigh(Km[np.ix_(tr, tr)])
co = Q @ ((Q.T @ (A[tr] - mu)) / (l[:, None] + LAM[pick][None]))
pred = mu + sum(x / sum(w) * (F[k] @ (F[k][tr].T @ co)) for x, k in zip(w, F) if x)
print(f'{m} {j} chosen {w}: share explained on the characters never used {share(A[te], pred[te]):.3f} | {time.time() - t0:.0f}s')
if 'net' in arg:
    for n in arg['net'].split(','):
        e = np.load(T / f'e_{m}_{j}_{n}.npz')
        assert (e['held'] == te).all()
        print(f"   network {n}: {share(A[te], e['pred'][te] @ W @ V):.3f}")
    q = sum(np.load(T / f'e_{m}_{j}_{n}.npz')['pred'] for n in arg['net'].split(',')) / len(arg['net'].split(',')) @ W @ V
    print(f'   networks together {share(A[te], q[te]):.3f}, half and half with the regression {share(A[te], .5 * q[te] + .5 * pred[te]):.3f}')
    pred = .5 * q + .5 * pred
Wi = np.linalg.inv(W.astype('f8'))
np.savez(T / f'e_{m}_{j}{tag}.npz', pred=(pred @ V.T @ Wi).astype('f4'), held=te, W=W)
