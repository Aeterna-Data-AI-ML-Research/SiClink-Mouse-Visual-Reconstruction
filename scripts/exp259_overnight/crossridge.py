"""EXP259: how much better is the image-predicted response (input of the c networks) with the predictions of the shared visual model added?
Averages over repeats 0-2 in 25 time steps, ridge as in arnet4.py, judged on characters left out and on repeat 3.      usage: crossridge.py mouse"""
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
from nce import OUT
G, B, m, t0 = 2748, 25, sys.argv[1], time.time()
S = [0, 0]
for j in range(1, 5):
    e = np.load(OUT / f'ev_{m}_{j}.npz')
    i = np.flatnonzero(e['kind'] == 0)
    i = i[np.argsort(e['label'][i], kind='stable')]
    t, u, U = e['t'][i], e['u'][i], int(e['units'])
    r, c = np.where(t >= 0)
    X = np.sqrt(np.bincount((r.astype(np.int64) * B + np.minimum(t[r, c] // 300, B - 1)) * U + u[r, c], minlength=len(t) * B * U).reshape(len(t), B * U).astype('f4'))
    X = (X - X.mean(0)) / X.reshape(-1, B, U).std((0, 1)).clip(.05).repeat(1).reshape(1, -1).repeat(B, 0).reshape(-1)
    X = X.reshape(G, 4, -1)
    S[0] = S[0] + X[:, :3].mean(1) / 4
    S[1] = S[1] + X[:, 3] / 4
Y, V = (s.astype('f8') - s.mean(0) for s in S)
z = np.load(OUT / f't2_ad_{m}.npz')
cp = np.load(OUT.parent / 'exp259_overnight/crosspred.npz')
st = lambda A: (A - A.mean(0)) / A.std() / A.shape[1]**.5
e_ = z['V'].shape[1] // int(z['nz'])
F0 = [st(z['V'][:, e_:3 * e_].astype('f8')), st(z['k'].astype('f8'))]
Fc = [st(cp[f'{m}_{q}'].astype('f8')) for q in '01']
fold = np.random.default_rng(3).permutation(G) % 8
ceil = (Y * V).sum() / len(Y)
for n, F in (('now', F0), ('with the shared visual model', F0 + Fc), ('shared visual model alone', Fc)):
    K = sum(f @ f.T for f in F)
    tr, best = np.trace(K), None
    d = sum(f.shape[1] for f in F)
    for lam in (1., 3., 10., 30.):
        l, Q = lam * tr / d, np.zeros_like(Y)
        for f in range(8):
            a, b = fold == f, fold != f
            Q[a] = K[np.ix_(a, b)] @ np.linalg.solve(K[np.ix_(b, b)] + l * np.eye(b.sum()), Y[b])
        ex = 1 - ((Y - Q)**2).sum() / (Y**2).sum()
        g = max((2 * h * (Q * V).sum() - h * h * (Q**2).sum()) / len(Y) for h in (.6, .8, 1., 1.2))
        if best is None or ex > best[0]:
            best = ex, lam, g
    print(f'{m} {n:30s} explains {best[0]:.4f} of the averages (ridge {best[1]:.0f}); of repeat 3, share of the reachable energy {best[2] / ceil:.3f} | {time.time()-t0:.0f}s', flush=True)
