"""EXP262, milestone 3: which properties of a shape make its drawing score lower? Learned on the check characters (official scores of the drawings, 5 repeats), then applied to the real shapes as a DIAGNOSIS (nothing goes back into a model or a drawing).
Properties per shape: error at the best practice image, overlap of the believed images with each other, entropy of the belief, ink of the believed images, size of the response, distance to the nearest training character (check characters only).
usage: why.py mouse temperature"""
import sys
import numpy as np
sys.path.insert(0, '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4')
from dec import T, data
m, t, M = sys.argv[1], float(sys.argv[2]), 300
rng = np.random.default_rng(0)
d = data(m, 6, '_AB', M, .5, None, 'oofu')
p = np.load(T / 'pool.npz')
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_AB.npz')
use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[p['kind']]
use[d['held']] = 0
w = np.flatnonzero(use > 0)
img = (p['images'][w] >= 128).reshape(len(w), -1).astype('f4')
ink, lp = img.sum(1), np.log(use[w]).astype('f4')
W = e['W']
P0 = e['pred'].astype('f4') @ W
c = P0[:2748].mean(0)
V = np.linalg.eigh(np.cov((P0[::3] - c).T))[1][:, ::-1][:, :M]
te = (f['te'].astype('f4') @ W - c) @ V
tr = d['one'][d['held']]
names = ['error at best image', 'overlap within belief', 'entropy', 'ink', 'size of response']


def props(trials, rep):
    L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / rep)).astype('f8'))).astype('f4')
    X = d['P'][w] @ L
    y = trials.mean(1) @ L
    l = y @ X.T - .5 * (X**2).sum(1)
    r = ((y**2).sum(1) - 2 * l.max(1)) / M
    q = (l + lp) / t
    q = np.exp(q - q.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    ent = -(q * np.log2(q.clip(1e-12))).sum(1)
    ov = []
    for v in q.astype('f8'):
        z = img[rng.choice(len(w), 40, p=v / v.sum())]
        i, a = z @ z.T, z.sum(1)
        ov.append((i / (a[:, None] + a[None] - i))[np.triu_indices(40, 1)].mean())
    return np.stack([r, np.array(ov), ent, q @ ink / 4096, (y**2).sum(1) / M], 1)


s = np.load(T / f'd_{m}_6_w0x_t62r0.npz')                              # drawings with the submitted settings on 257 check characters, official scores saved with them
sc = s['scores'][1]
sel = np.searchsorted(np.sort(d['held']), s['held_ids'])
sel = np.argsort(d['held'])[sel]
assert (d['held'][sel] == s['held_ids']).all()
A = props(tr, 5)
A, y = A[sel], sc
mu, sd = A.mean(0), A.std(0)
Z = np.c_[np.ones(len(A)), (A - mu) / sd]
lam = np.diag([0, 3, 3, 3, 3, 3.])
b = np.linalg.solve(Z.T @ Z + lam, Z.T @ y)
fold = rng.permutation(len(y)) % 8
cv = np.zeros(len(y))
for k in range(8):
    a = fold != k
    cv[~a] = Z[~a] @ np.linalg.solve(Z[a].T @ Z[a] + lam, Z[a].T @ y[a])
print(f'{m} check characters: score {y.mean():.2f}; held-out correlation of the predicted with the true score {np.corrcoef(cv, y)[0, 1]:.2f}')
print('   correlation with the score:', {n: round(float(np.corrcoef(A[:, i], y)[0, 1]), 2) for i, n in enumerate(names)})
five = np.stack([props(te[:, rng.permutation(20)[:5]], 5) for _ in range(2)]).mean(0)
for name, B in (('real shapes, 5 repeats', five), ('real shapes, 20 repeats', props(te, 20))):
    v = np.c_[np.ones(len(B)), (B - mu) / sd] @ b
    print(f'{m} {name}: predicted score {v.mean():.2f}; contributions against the check characters', {n: round(float(((B[:, i] - mu[i]) / sd[i]).mean() * b[i + 1]), 2) for i, n in enumerate(names)}, 'mean properties', B.mean(0).round(3), 'check', A.mean(0).round(3), flush=True)
