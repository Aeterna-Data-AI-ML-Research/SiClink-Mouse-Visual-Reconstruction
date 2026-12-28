"""EXP265: in which kind of response direction does the missed repeatable signal sit? Honest predictions oofg, session 6 training trials.
Whitening by the trial noise (shrunk as in the models, alpha .45) in three spaces: (a) all features (units x 12 time parts), (b) unit totals only (sum over time), (c) time course only (each unit's 12 parts minus its total).
For each: information = repeatable variance in whitened units (per trial), share explained by the model (one slope per whitened direction, directions = eigenvectors of the predicted covariance).   usage: decomp.py mouse"""
import sys
from pathlib import Path
import numpy as np
T = Path('/tmp/siclink260'); m = sys.argv[1]
f, o = np.load(T / f'f_{m}_6.npz'), np.load(T / f'oofg_{m}.npz')
ids = o['ids']; x = f['tr'].astype('f8')[ids]; n, K, D = x.shape; U = D // 12
x = x - x.mean((0, 1)); P = o['pred'].astype('f8'); P = P - P.mean(0)
def study(name, A):                                                          # A: linear map features -> space
    z, p = x @ A, P @ A
    Y = z.mean(1); r = (z - Y[:, None]).reshape(-1, z.shape[2]); S = r.T @ r / (n * (K - 1))
    l, E = np.linalg.eigh(S); l = l.clip(1e-9); a = .45
    l2 = (1 - a) * l + a * l.mean()                                          # shrunk noise spectrum
    Wh = E / np.sqrt(l2)
    Yw, pw = Y @ Wh, p @ Wh; nz = (l / l2) / K                               # noise variance of the average in each whitened direction
    ev, V = np.linalg.eigh(np.cov(pw.T)); V = V[:, ::-1]
    Yv, pv = Yw @ V, pw @ V; nv = np.einsum('dk,d,dk->k', V, nz, V)
    g = (pv * Yv).mean(0) / (pv**2).mean(0).clip(1e-12)
    rep = (Yv**2).mean(0) - nv; err = ((Yv - g * pv)**2).mean(0) - nv
    q = [int(len(rep) * t) for t in (.1, .3, 1)]
    print(f'{name:34s} dims {len(rep):5d}: information per trial {rep.sum():7.2f}, explained {1 - err.sum() / rep.sum():.3f} | by the first 10% / 30% of directions: '
          f'information {rep[:q[0]].sum():6.2f} / {rep[:q[1]].sum():6.2f}, explained {1 - err[:q[0]].sum() / rep[:q[0]].sum():.3f} / {1 - err[:q[1]].sum() / rep[:q[1]].sum():.3f}', flush=True)
I = np.eye(D)
tot = np.kron(np.eye(U), np.ones((12, 1)) / np.sqrt(12))                     # D x U: unit totals
Ct = np.linalg.qr(np.eye(12) - 1 / 12)[0][:, :11]                            # 12 x 11: time course without the total
tc = np.kron(np.eye(U), Ct)
study('all features', I); study('unit totals', tot); study('time course within units', tc)
# unit totals, but whitened one unit at a time (no noise shared between units used)
z, p = x @ tot, P @ tot; Y = z.mean(1); w = ((z - Y[:, None])**2).sum((0, 1)) / (n * (K - 1))
g = (p * Y).mean(0) / (p**2).mean(0); rep = ((Y**2).mean(0) - w / K) / w; err = (((Y - g * p)**2).mean(0) - w / K) / w
print(f'unit totals, each unit alone      dims {U:5d}: information per trial {rep.sum():7.2f}, explained {1 - err.sum() / rep.sum():.3f}')
