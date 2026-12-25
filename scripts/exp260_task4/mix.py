"""EXP260: do averages of finished drawings score better? Check characters, official scorer.      usage: mix.py mouse set set ...   (set = tag+tag+..., tags of d_{mouse}_6_{tag}.npz; the first set is the reference)"""
import sys
import numpy as np
import ocfdiff
from dec import T
m = sys.argv[1]
z = lambda t: np.load(T / f'd_{m}_6_{t}.npz')
h = z(sys.argv[2].split('+')[0])['held_ids']
y = (np.load(T / 'poolo.npz')['images'][h] >= 128).astype('f4')
res = []
for s in sys.argv[2:]:
    x = np.stack([z(t)['held'].astype('f4') for t in s.split('+')])
    assert all((z(t)['held_ids'] == h).all() for t in s.split('+'))
    x = x.mean(0) if not s.endswith('+') else x
    res.append((np.round(x * 255) / 255).astype('f4'))
v = ocfdiff.fast(np.concatenate(res), np.tile(y, (len(res), 1, 1))).reshape(len(res), -1)
for s, o in zip(sys.argv[2:], v):
    print(f'{m} {s:36s} {o.mean():.2f}  against the first {(o - v[0]).mean():+.2f} +- {(o - v[0]).std() / len(o)**.5:.2f}', flush=True)
