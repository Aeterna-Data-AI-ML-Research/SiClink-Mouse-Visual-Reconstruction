"""EXP260: cleaner targets for the response model of the new session. A character was shown 5 times in session 6, but 16 times to each mouse in recordings 1-4.
Step 1: regression from the MEASURED responses of recordings 1-4 (both mice) to those of session 6, predictions out of fold (10 folds), so a target never contains its own noise twice.
Step 2: target = weighted mean of the session 6 average and this prediction, weight per direction from the two error variances.
Only training characters; the 343 characters of the check get no cleaned target (they are never used for fitting).
writes /tmp/siclink260/t_{mouse}.npz: y [2748, directions] cleaned, V, W, w (weight of the measured average), gain in effective repeats      usage: clean.py mouse"""
import sys
import time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_encoder as E
T, t0, m = Path('/tmp/siclink260'), time.time(), sys.argv[1]
Y = np.load(T / f'f_{m}_6.npz')['tr']
N, K, D = Y.shape
W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, D) * np.sqrt(K / (K - 1)), alpha=.45)
Z = (Y @ W).astype('f8')
te = np.random.default_rng(9).permutation(N)[:N // 8]
tr = np.setdiff1d(np.arange(N), te)
C = Z[tr] - Z[tr].mean((0, 1))
S = (np.einsum('nki,nlj->ij', C, C, optimize=True) - np.einsum('nki,nkj->ij', C, C, optimize=True)) / (len(tr) * K * (K - 1))
V = np.linalg.eigh((S + S.T) / 2)[1][:, ::-1]
Z = Z @ V
A = Z.mean(1)
noise = ((Z - A[:, None])**2).sum((0, 1)) / (N * (K - 1)) / K
X = []
for q in ('mice1', 'mice2'):
    w = 0
    for s in range(1, 5):
        w = w + np.load(T / f'f_{q}_{s}.npz')['tr'].mean(1) / 4
    w = w - w.mean(0)
    X.append((w / np.sqrt((w**2).sum(1).mean())).astype('f8'))
own = 0 if m == 'mice1' else 1
LAM = np.geomspace(.003, 1000, 18)
fold = np.random.default_rng(6).permutation(len(tr)) % 10


def paths(Kaa, Kba, y):
    l, Q = np.linalg.eigh(Kaa)
    q, r = Kba @ Q, Q.T @ y
    return [(q / (l + x)) @ r for x in LAM]


share = lambda a, b, c: 1 - (((a - b)**2).sum() - noise.sum() * len(a)) / (((a - c)**2).sum() - noise.sum() * len(a))
best = None
for name, w in (('own mouse', (1, 0)), ('both mice', (1, .5)), ('both alike', (1, 1))):
    G = sum(a * x @ x.T for a, x in zip(w, (X[own], X[1 - own]))) / sum(w)
    o = np.zeros((len(LAM), len(tr), D), 'f4')
    for f in range(10):
        a, b = tr[fold != f], fold == f
        mu = A[a].mean(0)
        o[:, b] = np.stack([mu + p for p in paths(G[np.ix_(a, a)], G[np.ix_(tr[b], a)], A[a] - mu)])
    err = ((o - A[tr][None])**2).mean(1)
    pick = err.argmin(0)
    p = np.take_along_axis(o, pick[None, None], 0)[0]
    mu = A[tr].mean(0)
    h = mu + np.take_along_axis(np.stack(paths(G[np.ix_(tr, tr)], G[np.ix_(te, tr)], A[tr] - mu)), pick[None, None], 0)[0]
    r = share(A[tr], p, mu)
    print(f'{m} from the measured responses of recordings 1-4, {name}: share explained, folds {r:.3f}, characters of the check {share(A[te], h, mu):.3f} | {time.time() - t0:.0f}s', flush=True)
    if best is None or r > best[0]:
        best = r, p, err.min(0), h
_, p, err, h = best
e2 = (err - noise).clip(1e-6)                                    # error variance of the prediction itself
g = e2 / (e2 + noise)                                            # weight of the measured average
y = A.copy()
y[tr] = g * A[tr] + (1 - g) * p
eff = noise.sum() / (g**2 * noise + (1 - g)**2 * e2).sum()
sig = ((A[tr] - A[tr].mean(0))**2).mean(0) - noise
top = np.arange(60)
print(f'{m}: weight of the measured average {g.mean():.2f} (first 60 directions {g[top].mean():.2f}); error of the target falls by a factor {eff:.2f} (first 60 directions {noise[top].sum() / (g**2 * noise + (1 - g)**2 * e2)[top].sum():.2f})')
np.savez(T / f't_{m}.npz', y=y.astype('f4'), V=V, W=W, w=g, held=te)
