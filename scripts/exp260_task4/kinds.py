"""EXP260: what do the new shapes look like? For every test shape: average likelihood of the response over all practice images of one family (characters, recombined, random strokes).
Automatic and from the spikes only; nobody looks at or labels a test sample. Control: known characters kept out of the fits (their own image is not among the candidates).
usage: kinds.py mouse recording [enc=_r]"""
import sys
import numpy as np
from dec import T, data
m, j = sys.argv[1], int(sys.argv[2])
enc = dict(a.split('=') for a in sys.argv[3:]).get('enc', '_r')
d = data(m, j, enc, 300)
kind = np.load(T / 'pool.npz')['kind'].copy()
ink = (np.load(T / 'pool.npz')['images'] >= 128).mean((1, 2))
kind[kind == 0] = 1                                                    # all characters together
kind[d['held']] = 9
for name, Q, n in (('test shapes', d['Q'], 20), ('control: known characters', d['Y'][d['held']], d['K'])):
    S = 1.5 * d['H'] @ d['H'].T + np.diag(d['noise']**2 / n)
    L = np.linalg.cholesky(np.linalg.inv(S.astype('f8')))
    a, b = Q @ L, d['P'] @ L
    ll = -.5 * ((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T)
    ev = np.stack([np.logaddexp.reduce(ll[:, kind == k], 1) - np.log((kind == k).sum()) for k in (1, 2, 3)], 1)
    p = np.ones(3) / 3                                                  # shares of the families, by expectation-maximization
    for _ in range(300):
        r = np.exp(ev - ev.max(1, keepdims=True)) * p
        r /= r.sum(1, keepdims=True)
        p = r.mean(0)
    w = np.exp(ll - ll.max(1, keepdims=True))
    w[:, kind == 9] = 0
    w /= w.sum(1, keepdims=True)
    c = (((a - b[ll.argmax(1)])**2).mean(1))
    print(f'{m} {j} {name}: shares characters / recombined / strokes {p.round(2)}; best family {np.bincount(ev.argmax(1), minlength=3) / len(ev)}; '
          f'expected ink {(w @ ink).mean():.3f} (spread {(w @ ink).std():.3f}); misfit of the best image {np.median(c):.2f}')
print('ink of the families', [round(float(ink[kind == k].mean()), 3) for k in (1, 2, 3)], 'spread', [round(float(ink[kind == k].std()), 3) for k in (1, 2, 3)])
