"""EXP259: same question as overlap.py over the whole range of lags and in both directions, and the within-trial refractory dip as a yardstick.
d = time in the later trial minus time in the earlier one, same unit, in samples. A shared stretch gives a sharp peak at one negative d; back-to-back windows give a dip at d = -7,500.      usage: overlap2.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
from nce import OUT
from bnet2 import pairs2
W = 7500
rng = np.random.default_rng(0)


def hist(e, x, y):
    """same-unit differences y - x, one bin per sample, from -7499 to 7499"""
    t, u = e['t'], e['u']
    h = np.zeros(2 * W, np.int64)
    for a, b in zip(x, y):
        na, nb = (t[a] >= 0).sum(), (t[b] >= 0).sum()
        s = u[a, :na][None] == u[b, :nb][:, None]
        i, k = np.nonzero(s)
        h += np.bincount(t[b, i].astype(int) - t[a, k].astype(int) + W, minlength=2 * W)
    return h


for m, j in (('mice1', 1), ('mice1', 3), ('mice2', 1), ('mice2', 4)):
    e = np.load(OUT / f'ev_{m}_{j}.npz')
    e = {k: e[k] for k in ('t', 'u')}
    q = np.asarray(pairs2(m, j, 'g3h'))
    if q.dtype == object:
        q = np.concatenate(list(q), 1)
    q = q if q.shape[0] == 5 else q.T
    x, y = q[0].astype(int)[:2500], q[1].astype(int)[:2500]
    k = rng.permutation(len(x))
    own = hist(e, x, x)
    own[W] = 0
    A, B = hist(e, x, y), hist(e, x, y[k])
    print(f'{m} {j}: {len(x)} borders')
    w = own[W:W + 180].reshape(-1, 15).sum(1)
    print('   within a trial, same unit, 0-6 ms in 0.5 ms steps:', w.tolist(), '; at 20 ms:', int(own[W + 600:W + 615].sum()))
    z = (A - B) / np.sqrt(A + B + 1.)
    top = np.argsort(-z)[:4]
    print('   sharpest excess of known over shuffled, single samples:', [(int(i - W), int(A[i]), int(B[i]), round(float(z[i]), 1)) for i in top], '(chance for 15,000 lags: about 4)')
    f = lambda h, a, b: h[a + W:b + W].reshape(-1, 15).sum(1)
    for nm, a in (('x then y', -W + 0), ('y then x', W - 180)):
        print(f'   {nm}: border 6 ms in 0.5 ms steps, known {f(A, a, a + 180).tolist()} shuffled {f(B, a, a + 180).tolist()}')
    c = 150
    zz = (A.reshape(-1, c).sum(1) - B.reshape(-1, c).sum(1)) / np.sqrt(A.reshape(-1, c).sum(1) + B.reshape(-1, c).sum(1) + 1.)
    i = np.argsort(-np.abs(zz))[:5]
    print('   largest differences in 5 ms steps (d in ms, z):', [(round(float((k_ * c - W) / 30), 0), round(float(zz[k_]), 1)) for k_ in i], flush=True)
