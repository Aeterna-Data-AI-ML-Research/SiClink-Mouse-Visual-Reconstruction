"""EXP262: the wide practice set (poolxv, 397,261 images) and the 640,000 simple signs (bigpool.py) are too many for this computer's memory. Keeps for every mouse only the images that matter for at least one of its 300 real shapes:
those that carry the first 99.8% of the belief at a temperature ABOVE the one used for drawing. Inference only, nothing is learned or tuned; the weights are those fixed beforehand, per image. Runs on the Mac only.
writes poolk_{mouse}.npz (images, kind, names), e_{mouse}_6_GK.npz and prints the number kept      usage: prune.py mouse weights_xv enc_big temp [share=.998]"""
import sys
import zipfile
import numpy as np
from pathlib import Path
sys.path.insert(0, '/tmp/siclink262/scripts/exp260_task4')
from dec import T, data
m, w0, big, temp = sys.argv[1], np.array([float(x) for x in sys.argv[2].split(',')]), sys.argv[3], float(sys.argv[4])
share = float(dict(a.split('=') for a in sys.argv[5:]).get('share', .998))


def rows(path, name, n=20000):
    """blocks of an array inside an uncompressed npz, without reading all of it"""
    with zipfile.ZipFile(path) as z, z.open(name + '.npy') as f:
        v = np.lib.format.read_magic(f)
        shape, order, dt = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        assert not order
        k = int(np.prod(shape[1:])) * dt.itemsize
        for i in range(0, shape[0], n):
            c = min(n, shape[0] - i)
            yield i, np.frombuffer(f.read(c * k), dt).reshape(c, *shape[1:])


d = data(m, 6, '_GXV', 300, .5, None, 'oofg')
L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / 20)).astype('f8'))).astype('f4')
kv, kb = np.load(T / 'poolxv.npz')['kind'], 40 + np.load(T / 'bigpool.npz')['fam'][2748:].astype('i2')
n = np.bincount(np.concatenate([kv, kb]), minlength=45)
w = np.zeros(45)
w[:len(w0)] = w0
for new, old in [(40, 3)] + [(41 + i, 30 + i) for i in range(4)]:                  # the big families take over the total weight of the small ones, as in widepool3.py
    w[new], w[old] = w[old] * n[old] / n[new], 0
print('weights', ','.join(f'{x:.5f}'.rstrip('0').rstrip('.') or '0' for x in w))
y = d['Q'] @ L
ll = []
for P in [d['P'][i:i + 20000] for i in range(0, len(kv), 20000)] + [p[max(0, 2748 - i):].astype('f4') @ d['lin'] + d['off'] for i, p in rows(T / f'e_{m}_6{big}.npz', 'pred')]:
    X = P @ L
    ll.append(((y @ X.T - .5 * (X**2).sum(1)) / temp).astype('f4'))
kind = np.concatenate([kv, kb])
l = np.concatenate(ll, 1) + np.log(w[kind].clip(1e-30)).astype('f4')
assert l.shape[1] == len(kind)
keep, mass = np.zeros(len(kind), bool), np.zeros(45)
for v in l:
    q = np.exp(v - v.max())
    q /= q.sum()
    o = np.argsort(-q)
    keep[o[:int(np.searchsorted(np.cumsum(q[o]), share)) + 1]] = True
    mass += np.bincount(kind, q, minlength=45) / len(l)
keep[:2748] = True                                                                # other scripts expect the training characters first
keep &= (w[kind] > 0) | (np.arange(len(kind)) < 2748)
i = np.flatnonzero(keep)
a, b = i[i < len(kv)], i[i >= len(kv)] - len(kv) + 2748
print(f'{m}: {len(i)} of {len(kind)} images kept ({len(a)} and {len(b)}), at temperature {temp}', flush=True)


def take(path, name, at):
    at, r = np.sort(at), []
    for s, x in rows(path, name):
        j = at[(at >= s) & (at < s + len(x))] - s
        if len(j):
            r.append(x[j].copy())
    return np.concatenate(r)


z = np.load(T / 'poolxv.npz')
np.savez(T / f'poolk_{m}.npz', images=np.concatenate([take(T / 'poolxv.npz', 'images', a), take(T / 'bigpool.npz', 'images', b)]), kind=kind[i], names=z['names'])
e = np.load(T / f'e_{m}_6_GXV.npz')
np.savez(T / f'e_{m}_6_GK.npz', pred=np.concatenate([take(T / f'e_{m}_6_GXV.npz', 'pred', a), take(T / f'e_{m}_6{big}.npz', 'pred', b)]), held=e['held'], W=e['W'])
