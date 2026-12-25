"""When does a character's own response start? Agreement between repeats within a session, 5 ms steps (previous characters differ)."""
import numpy as np
from prep import OUT
for m in ('mice1', 'mice2'):
    C = np.zeros((4, 24))
    for j in range(1, 5):
        z = np.load(OUT / f'ev_{m}_{j}.npz'); o = np.flatnonzero(z['kind'] == 0); o = o[np.argsort(z['label'][o], kind='stable')]; t, u, U = z['t'][o] / 150., z['u'][o], int(z['units']); ok = (t >= 0) & (t < 24); tr = np.broadcast_to(np.arange(len(o))[:, None], t.shape)[ok]
        x = np.bincount((tr * U + u[ok]) * 24 + t[ok].astype(int), minlength=len(o) * U * 24).reshape(-1, 4, U, 24).astype('f4'); x -= x.mean((0, 1)); s = x.sum(1); num = (s**2).sum((0, 1)) - (x**2).sum((0, 1, 2)); C[j - 1] = num / 3 / (x**2).sum((0, 1, 2))
    print(m, 'repeat agreement x1000 per 5 ms bin from 20 ms:', dict(zip(range(20, 90, 5), (1000 * C.mean(0)[4:18]).round(1).tolist())), 'noise s.e. ~0.1')
