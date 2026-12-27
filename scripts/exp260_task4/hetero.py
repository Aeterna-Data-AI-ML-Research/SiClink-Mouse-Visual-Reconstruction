"""EXP260: is the response model equally wrong for all shapes? Honest errors of all 2,748 training characters (ooff: every character predicted by models that never saw it) against properties of the image that are known for any practice image:
ink, predicted response strength, distance to the nearest training character. If they explain the size of the error, the belief can use an error size per practice image.
s(x) = exp(a + b' z(x)); fit and test on different halves of the characters: mean log likelihood per character with common size against own size.       usage: hetero.py mouse"""
import sys
import numpy as np
from scipy.optimize import minimize
from dec import T, data
m, M = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300
d = data(m, 6, '_F', M, .5, None, 'ooff')
o = np.load(T / f'ooff_{m}.npz')
e = np.load(T / f'e_{m}_6_F.npz')
ids = o['ids']
lin, off = d['lin'], d['off']
P = o['pred'].astype('f4') @ lin + off                               # honest predictions in the same directions
Y = d['Y'][ids]
R = Y - P
img = np.load(T / 'poolo.npz')['images'][:2748]
B = (img >= 128).reshape(2748, -1).astype('f4')
ink = B.sum(1)
I = B @ B.T
D = ink[:, None] + ink[None] - 2 * I
np.fill_diagonal(D, 1e9)
near = np.sqrt(np.partition(D, 5, 1)[:, :5].mean(1))
edge = np.abs(np.diff(img.astype('f4'), axis=1)).sum((1, 2)) + np.abs(np.diff(img.astype('f4'), axis=2)).sum((1, 2))
C, n = d['H'] @ d['H'].T, np.diag(d['noise']**2 / 5)
l, V = np.linalg.eigh(np.linalg.solve(np.linalg.cholesky(n), np.linalg.solve(np.linalg.cholesky(n), C).T))          # directions in which noise = 1 and model error = l
L = np.linalg.inv(np.linalg.cholesky(n)).T @ V
r = (R @ L)**2
z = np.c_[np.log(ink), np.log((P**2).sum(1)), np.log(near), np.log(edge)][ids] if len(P) == 2748 else np.c_[np.log(ink[ids]), np.log((P**2).sum(1)), np.log(near[ids]), np.log(edge[ids])]
z = (z - z.mean(0)) / z.std(0)
print(m, 'error per direction, whitened by the assumed total', round(float((r / (1 + l.clip(0))).mean()), 3), '; correlation of its size with ink, strength, distance to the nearest, edges', [round(float(np.corrcoef((r / (1 + l.clip(0))).mean(1), z[:, k])[0, 1]), 3) for k in range(4)])
h = np.random.default_rng(0).permutation(len(ids)) % 2


def nll(w, q, cols):
    s = np.exp(w[0] + (z[q][:, cols] @ w[1:] if cols else 0.))[:, None] if cols else np.full((q.sum(), 1), np.exp(w[0]))
    v = 1 + s * l.clip(0)
    return .5 * float((np.log(v) + r[q] / v).sum(1).mean())


for cols in ([], [0], [1], [2], [3], [0, 1, 2, 3]):
    g = []
    for a in (0, 1):
        w = minimize(nll, np.zeros(1 + len(cols)), args=(h == a, cols), method='Nelder-Mead' if len(cols) < 2 else 'Powell').x
        g.append(nll(w, h != a, cols))
    print(m, 'columns', cols, 'log likelihood per character on the other half', round(-np.mean(g), 3), 'weights', w.round(3), flush=True)
