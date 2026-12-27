"""EXP260: quick look (processor only) at noknown.sh. Mean overlap of the believed practice images with the true check character, with and without the other training characters among them; and how much belief the 300 real shapes put on training characters.
usage: noknown.py mouse temperature"""
import sys
import numpy as np
from dec import data
m, t = sys.argv[1], float(sys.argv[2])
p = np.load('/tmp/siclink260/pool.npz')
img, kd = p['images'], np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])
d = data(m, 6, '_AB', 300, .5, None, 'oofu')
use = kd[p['kind']]
use[d['held']] = 0
w = np.flatnonzero(use > 0)
L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / 5)).astype('f8')))
X, Y = d['P'][w] @ L, d['Y'][d['held']] @ L
ll = (Y @ X.T - .5 * (X**2).sum(1) + np.log(use[w])) / t
b = (img[w] >= 128).reshape(len(w), -1).astype('f4')
y = (img[d['held']] >= 128).reshape(len(d['held']), -1).astype('f4')
i = y @ b.T
iou = i / (y.sum(1)[:, None] + b.sum(1)[None] - i)
known = p['kind'][w] == 0


def soft(l):
    q = np.exp(l - l.max(1, keepdims=True))
    return q / q.sum(1, keepdims=True)


q1, q0 = soft(ll), soft(np.where(known, -1e9, ll))
a, c = (q1 * iou).sum(1), (q0 * iou).sum(1)
k = q1[:, known].sum(1)
print(f'{m}: belief on training characters {k.mean():.3f} (they are {known.mean():.1%} of the images), leading in {known[q1.argmax(1)].mean():.1%}; overlap of the believed images with the true one: with {a.mean():.4f}, without {c.mean():.4f}, difference {(c - a).mean():+.4f} +- {(c - a).std() / len(a)**.5:.4f}; '
      f'where training characters hold more than half ({(k > .5).sum()}): {a[k > .5].mean():.3f} -> {c[k > .5].mean():.3f}')
