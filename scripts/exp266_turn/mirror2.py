"""EXP266: the remaining 19,628 ordinary characters of the practice set under the seven turns and mirrorings (mirror.py holds the 2,748 training characters and 7,252 others), to see whether the share of real shapes
with a clear lead GROWS with the coverage (it would, about threefold, if the shapes were such changed characters).      usage: mirror2.py   ->   /tmp/siclink260/poolmr2.npz"""
import numpy as np
z = np.load('/tmp/siclink260/pool.npz'); im, kind = z['images'], z['kind']
rng = np.random.default_rng(15)
had = np.r_[np.arange(2748), np.sort(rng.choice(np.flatnonzero(kind == 1), 7252, replace=False))]
ch = np.setdiff1d(np.flatnonzero(kind <= 1), had); X = im[ch]
CH = {1: lambda a: a[:, :, ::-1], 2: lambda a: a[:, ::-1], 3: lambda a: np.rot90(a, 1, (1, 2)), 4: lambda a: np.rot90(a, 2, (1, 2)), 5: lambda a: np.rot90(a, 3, (1, 2)),
      6: lambda a: a.transpose(0, 2, 1), 7: lambda a: np.rot90(a, 2, (1, 2)).transpose(0, 2, 1)}
out, code = [im[:2748]], [np.full(2748, -1)]
for k, f in CH.items():
    out.append(np.ascontiguousarray(f(X))); code.append(k * 100000 + ch)
out, code = np.concatenate(out), np.concatenate(code)
np.savez('/tmp/siclink260/poolmr2.npz', images=out, code=code); print(len(out), 'pictures of', len(ch), 'characters')
