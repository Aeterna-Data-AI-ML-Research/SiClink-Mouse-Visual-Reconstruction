# Does using more of the next trial (state residual, not only 0-40 ms) add information? Same-trial calibration, disjoint glyphs.
import sys
import numpy as np
m, s = sys.argv[1], sys.argv[2]; G = 2748
z = np.load(f'train_{m}_{s}.npz'); o = np.argsort(z['y'], kind='stable'); C = z['C'][o]; U = C.shape[1]
def feat(a, b, res):
    x = np.sqrt(C[..., a:b].sum(-1, dtype=np.float32) + .375)
    if res: x = x.reshape(G, 4, U); x = (x - x.mean(1, keepdims=True)).reshape(-1, U)
    return (x - x.mean(0)) / (x.std(0) + 1e-3)
f = np.repeat(np.random.default_rng(0).integers(0, 2, G), 4); tr, te = f == 0, np.where(f == 1)[0][:2500]
def info(X, Y, lam, k):
    W = np.linalg.solve(X[tr].T @ X[tr] + lam * np.eye(X.shape[1], dtype=np.float32), X[tr].T @ Y[tr]); R = Y[tr] - X[tr] @ W
    A = np.linalg.inv(.5 * R.T @ R / tr.sum() + .5 * np.diag((R ** 2).mean(0))); P = X[te] @ W
    if k: V = np.linalg.svd(X[tr] @ W, full_matrices=False)[2][:k]; P = P @ V.T @ V
    P -= P.mean(0); PA = P @ A; L = PA @ Y[te].T - .5 * (PA * P).sum(1)[:, None]; r = []
    for T in (.2, .35, .5, .7):
        Q = T * L; c = Q.max(0); r.append((np.diag(Q) - c - np.log(np.exp(Q - c).mean(0))).mean())
    return np.round(r, 2)
for nm, xs, ys in (('40ms raw       ', [(2, 12), (12, 22), (22, 32), (32, 42)], [(42, 50, 0)]),
                   ('40+60ms residual', [(0, 10), (10, 20), (20, 30)], [(30, 38, 1), (38, 50, 1)]),
                   ('125ms residual  ', [(0, 12), (12, 25)], [(25, 33, 1), (33, 50, 1)])):
    X = np.hstack([feat(a, b, ys[0][2]) for a, b in xs]); Y = np.hstack([feat(*y) for y in ys])
    print(m, nm, 'nats T=.2/.35/.5/.7 full', info(X, Y, 4000, 0), 'rank8', info(X, Y, 4000, 8))
