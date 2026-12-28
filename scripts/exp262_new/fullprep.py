"""EXP262: small input files for fullgpu.py: the 343 check characters with the noise of 20 trials, in the 300 directions of the belief and in all response components; error matrices old and corrected.
Each half of the check characters is judged with the correction measured on the other half. Response with 20 trials = calibrated prediction + measured rest, shrunk per direction to the size it has with 20 trials (outside the 300 directions: noise only, factor 1/2).
Training recordings only.      usage: fullprep.py mouse      -> /tmp/siclink262/up_full/full_{mouse}.npz"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m, M, K = sys.argv[1], 300, 5
d = data(m, 6, '_famb', M, .5, None, 'oofu')
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz')
W, held, tr = e['W'].astype('f4'), e['held'], f['tr'].astype('f4')
P = e['pred'].astype('f4'); c = (P[:2748] @ W).mean(0); S3 = np.cov((P[::3] @ W - c).T); V = np.linalg.eigh(S3)[1][:, ::-1][:, :M].astype('f4')
s_ = np.sign((((P[:50] @ W - c) @ V) * d['P'][:50]).sum(0)); X = d['P'][held]                              # same directions as dec.data, checked:
Y = (tr.mean(1) @ W - c) @ V; assert np.abs(Y - d['Y']).max() < 2e-2 * np.abs(d['Y']).max(), np.abs(Y - d['Y']).max()
no = d['noise']**2; r = d['res']; C0 = r.T @ r / len(r); rc = Y[held] - X
psd = lambda C: (lambda l, Q: (Q * l.clip(1e-4)) @ Q.T)(*np.linalg.eigh(C)); sh = lambda C, s: (1 - s) * C + s * np.diag(np.diag(C))
smooth = lambda v: np.array([np.mean(v[max(0, j - max(2, j // 4)):j + max(2, j // 4) + 1]) for j in range(M)])
e0 = smooth(np.diag(C0) - no / K); q = np.random.default_rng(99).permutation(len(held)); part = np.zeros(len(held), 'i4'); part[q[len(q) // 2:]] = 1
y5 = tr[held].mean(1) @ W - c; y20 = np.zeros_like(X); full = np.zeros_like(y5); Et = []
pf = P[held] @ W - c
for h in (0, 1):                                                                                           # part h is judged with the correction from part 1 - h
    e1 = np.maximum((rc[part != h]**2).mean(0) - no / K, 0); D = np.sqrt(np.clip(smooth(e1) / np.maximum(e0, 1e-4), .05, 1.5)); et = np.maximum(smooth(e1), 1e-3)
    Et.append(D[:, None] * psd(sh(C0, .8) - np.diag(no / K)) * D); sc = np.sqrt((et + no / 20) / (et + no / K)); i = np.flatnonzero(part == h)
    y20[i] = X[i] + rc[i] * sc
    o = y5[i] - pf[i]; o = o - (o @ V) @ V.T
    full[i] = y5[i] - .5 * o + (y20[i] - Y[held][i]) @ V.T
a = np.load(T / f'e_{m}_6_famb.npz')['pred'][:3]                                                             # only a shape check
np.savez('/tmp/siclink262/up_full/full_' + m + '.npz', y20=y20.astype('f4'), full=full.astype('f4'), mid=c.astype('f4'), W=W, part=part, held=held, Ea=psd(sh(C0, .5) - np.diag(no / K)).astype('f4'), Et=np.stack(Et).astype('f4'),
         noise2=no.astype('f4'), Y=d['Y'].astype('f4'), tr=(tr.reshape(-1, tr.shape[-1]) @ W - c).reshape(2748, K, -1).astype('f2'))
print(m, 'saved; rest per direction 0-10 / 10-30 / 30-60 with 5 trials', [round(float((rc[:, a:b]**2).mean()), 3) for a, b in ((0, 10), (10, 30), (30, 60))], 'with 20', [round(float(((y20 - X)[:, a:b]**2).mean()), 3) for a, b in ((0, 10), (10, 30), (30, 60))])
