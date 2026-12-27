"""EXP262: what would it be worth to know the SORT of the new shapes? TRAINING characters only (343 check characters no model saw, 5 repeats): those that are light (ink < .18) without a clean cut, the sort nearest to the
new shapes (moments.py). Belief over the basic practice set (own picture left out, as for a new shape) with equal weights, and with the images of that sort weighted 3, 10, 30 times.
Stand-in for the score: similarity (blurred, centred) of the believed average picture to the true one, and of the best single image.  No test recordings.      usage: priorgain.py mouse"""
import sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
from dec import T, data
import halves3
m = sys.argv[1]
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held = d['P'], d['Y'], d['noise'], d['H'], np.asarray(d['held'])
z = np.load(T / 'pool.npz')
I, kind = z['images'], z['kind']
ink = (I >= 128).mean((1, 2))
c1, c0 = halves3.cut(I, 1)[1], halves3.cut(I, 0)[1]
sort = (ink < .18) & (c1 > 2) & (c0 > 2) & (kind <= 1)
A = np.linalg.inv(H @ H.T + np.diag(noise**2 / 5)).astype('f4')
XA = P @ A
E = Y[held] @ XA.T - .5 * (XA * P).sum(1)
E[np.arange(len(held)), held] = -1e9
F = gaussian_filter(I[:, ::1].astype('f4'), (0, 1.5, 1.5))[:, ::2, ::2].reshape(len(I), -1)
F -= F.mean(1, keepdims=True); F /= np.linalg.norm(F, axis=1, keepdims=True)
for nm, g in (('light, no clean cut', np.flatnonzero(sort[held])), ('all other check characters', np.flatnonzero(~sort[held]))):
    print(f'{m}, {nm}: {len(g)} characters; the sort is {sort.mean():.1%} of the practice set')
    for w in (1, 3, 10, 30):
        L = E[g] / 3.5 + np.log(np.where(sort, w, 1.))
        Q = np.exp(L - L.max(1, keepdims=True)); Q /= Q.sum(1, keepdims=True)
        M = Q @ F
        s = (M * F[held[g]]).sum(1) / np.linalg.norm(M, axis=1)
        e = (Q * (F[held[g]] @ F.T)).sum(1)
        print(f'   weight x{w:<3d} belief in the sort {Q[:, sort].sum(1).mean():.2f} | similarity of the average picture {s.mean():.4f}, mean similarity of the believed images {e.mean():.4f}')
