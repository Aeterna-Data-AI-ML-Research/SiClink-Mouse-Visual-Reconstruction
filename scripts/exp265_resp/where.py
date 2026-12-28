"""EXP265: where does the repeatable response that the models miss sit? Raw features (units x 12 time parts of about 21 ms), honest predictions oofg, one slope per feature.
Per time part and per unit: repeatable variance (covariance between different repeats), share of it explained. Training recordings only.     usage: where.py mouse"""
import sys
from pathlib import Path
import numpy as np
T = Path('/tmp/siclink260'); m = sys.argv[1]
f, o = np.load(T / f'f_{m}_6.npz'), np.load(T / f'oofg_{m}.npz')
ids = o['ids']; x = f['tr'].astype('f4')[ids]; n, K, D = x.shape; U = D // 12
x = x - x.mean(0); P = o['pred'].astype('f4'); P = P - P.mean(0)
Y = x.mean(1)
within = ((x - Y[:, None])**2).sum((0, 1)) / (n * (K - 1))
rep = (Y**2).mean(0) - within / K                                            # repeatable variance per feature
g = (P * Y).mean(0) / (P**2).mean(0).clip(1e-9)
err = ((Y - g * P)**2).mean(0) - within / K
for name, shape, ax in (('time part', (U, 12), 0), ('time part (other layout)', (12, U), 1)):
    r, e_, w = (v.reshape(shape).sum(ax) for v in (rep, err, within))
    print(name, 'repeatable:', (r / r.sum()).round(3), '\n   share explained:', (1 - e_ / r).round(2), '\n   repeatable / one trial:', (r / w).round(3))
r, e_ = rep.reshape(U, 12).sum(1), err.reshape(U, 12).sum(1); w = within.reshape(U, 12).sum(1)
sh = 1 - e_ / r; od = np.argsort(-r)
print(f'{m}: {U} units; repeatable variance total {r.sum():.1f}, missed {e_.sum():.1f} ({e_.sum() / r.sum():.2f})')
print('units by repeatable variance (share of total | share explained | repeatable / trial variance):')
for u in od[:25]:
    print(f'  unit {u:3d}: {r[u] / r.sum():.3f} | {sh[u]:+.2f} | {r[u] / w[u]:.3f}')
cum = np.cumsum(e_[np.argsort(-e_)]) / e_.sum()
print('the missed part: the worst 5 / 10 / 20 / 40 units hold', cum[[4, 9, 19, 39]].round(2))
np.save(f'/tmp/siclink262/where_{m}.npy', np.stack([rep, err, within]))
