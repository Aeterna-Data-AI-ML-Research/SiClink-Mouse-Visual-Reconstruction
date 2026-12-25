# same order in both mice? ridge-map mouse1 group sums -> mouse2 group sums on held-out glyphs; null = shuffled glyphs
import numpy as np
G = 2748
def grp(m, k):
    o = []
    for s in range(1, 5):
        x = np.sqrt(np.load(f'c_{m}_{s}.npz')[k].astype(np.float32) + .375)
        x = (x - x.mean(0)) / (x.std(0) + 1e-6); o.append(x.reshape(G, 4, -1).sum(1))
    x = np.mean(o, 0); return (x - x.mean(0)) / x.std(0)
rng = np.random.default_rng(0); f = rng.integers(0, 5, G)
def cv(X, Y, lam=3000):
    P = np.zeros_like(Y)
    for k in range(5):
        t = f != k
        P[~t] = X[~t] @ np.linalg.solve(X[t].T @ X[t] + lam * np.eye(X.shape[1]), X[t].T @ Y[t])
    P = (P - P.mean(0)) / (P.std(0) + 1e-9); return (P * Y).mean()
for k, n in (('e', 'early 0-40ms'), ('l', 'late 200-250ms')):
    A, B = grp('mice1', k), grp('mice2', k)
    nul = [cv(A, B[rng.permutation(G)]) for _ in range(20)]; r = cv(A, B)
    print(n, 'mouse1->mouse2 held-out r %.4f null %.4f +- %.4f z %.1f' % (r, np.mean(nul), np.std(nul), (r - np.mean(nul)) / np.std(nul)))
