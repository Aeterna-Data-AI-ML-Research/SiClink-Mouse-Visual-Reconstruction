"""EXP260: score of the check characters by their distance to the nearest practice image (near.py)      usage: ood.py mouse tag"""
import sys
import numpy as np
import ocfdiff
from dec import T
m, t = sys.argv[1:3]
z, n = np.load(T / f'd_{m}_6_{t}.npz'), np.load(T / 'near_held.npy')
y = (np.load(T / 'poolo.npz')['images'][z['held_ids']] >= 128).astype('f4')
o = ocfdiff.fast((np.round(z['held'] * 255) / 255).astype('f4'), y)
n = n if n.ndim == 1 else n.max(1)
q = np.argsort(n)
ink = y.mean((1, 2))
print(f'{m} {t}: all {o.mean():.2f}; ' + '; '.join(f'{a}: {o[i].mean():.2f} +- {o[i].std() / len(i)**.5:.2f} (nearest overlap {n[i].mean():.2f})' for a, i in (('10% farthest', q[:34]), ('next 40%', q[34:171]), ('nearest 50%', q[171:]))) + f'; sparse half {o[ink < np.median(ink)].mean():.2f}, dense half {o[ink >= np.median(ink)].mean():.2f}')
