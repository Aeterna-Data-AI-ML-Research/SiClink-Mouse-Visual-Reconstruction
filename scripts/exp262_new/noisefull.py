"""EXP262: Task 4, trial noise as a full covariance instead of one variance per direction; and trials weighted by how usual they are. TRAINING characters only: 343 check characters no model saw, 5 repeats.
Judged by: bits about the own picture among the practice pictures (own picture included), similarity of the believed average picture (own picture left out).      usage: noisefull.py mouse"""
import sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
from dec import T, data
m = sys.argv[1]
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, H, held, one = d['P'], d['H'], np.asarray(d['held']), d['one']                # one [2748, 5, M]
I = np.load(T / 'pool.npz')['images']
o = np.setdiff1d(np.arange(2748), held)
r = one[o] - one[o].mean(1, keepdims=True)
N = np.einsum('ijk,ijl->kl', r, r, optimize=True) / (len(o) * 4)
dg = np.diag(np.diag(N))
ev = np.linalg.eigvalsh(N / np.sqrt(np.outer(np.diag(N), np.diag(N))))[::-1]
print(f'{m}: trial noise, strongest shared directions (1 = none shared): {ev[:6].round(1)}; model error {np.trace(H @ H.T) / 300:.3f}, noise of one trial {np.trace(N) / 300:.3f}')
F = gaussian_filter(I.astype('f4'), (0, 1.5, 1.5))[:, ::2, ::2].reshape(len(I), -1)
F -= F.mean(1, keepdims=True); F /= np.linalg.norm(F, axis=1, keepdims=True)
Y5 = one[held]
# a trial's unusualness: size of its rest after the shared directions; soft weights
ref = {}
for nm, C in (('one variance per direction (now)', dg), ('full covariance', N), ('half and half', .5 * N + .5 * dg)):
    for wn in ('mean of the 5 repeats',) + (('median-like mean',) if nm.startswith('full') else ()):
        Y = Y5.mean(1)
        if wn == 'median-like mean':
            Ni = np.linalg.inv(N)
            w = np.ones(Y5.shape[:2])
            for _ in range(5):
                Y = (w[:, :, None] * Y5).sum(1) / w.sum(1)[:, None]
                q = Y5 - Y[:, None]
                w = (300 + 30) / (np.einsum('ijk,kl,ijl->ij', q, Ni, q, optimize=True) + 30)
        A = np.linalg.inv(H @ H.T + C / 5).astype('f4')
        XA = P @ A
        E = Y.astype('f4') @ XA.T - .5 * (XA * P).sum(1)
        for t in (1.5, 2.5, 3.5):
            L = E / t
            own = L[np.arange(len(held)), held]
            bits = (own - np.logaddexp.reduce(L.astype('f8'), axis=1) + np.log(len(I))) / np.log(2)
            L2 = L.copy(); L2[np.arange(len(held)), held] = -1e9
            Q = np.exp(L2 - L2.max(1, keepdims=True)); Q /= Q.sum(1, keepdims=True)
            M = Q @ F
            s = (M * F[held]).sum(1) / np.linalg.norm(M, axis=1)
            k = (t,)
            if nm.endswith('(now)'):
                ref[k] = (bits, s)
            db, ds = bits - ref[k][0], s - ref[k][1]
            print(f'   {nm:34s} {wn:22s} temperature {t}: bits {bits.mean():.2f} ({db.mean():+.2f} +- {db.std() / len(db)**.5:.2f}), similarity {s.mean():.4f} ({ds.mean():+.4f} +- {ds.std() / len(ds)**.5:.4f})', flush=True)
