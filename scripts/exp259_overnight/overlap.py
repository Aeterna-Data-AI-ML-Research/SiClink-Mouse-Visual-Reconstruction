"""EXP259: do the windows of neighbouring trials overlap or leave a gap? If the true period is P samples and the window is 7,500, a spike in the shared part would appear in both trials, exactly 7,500 - P samples apart.
Counts same-unit spike pairs across known borders by lag, in single samples (30 kHz), against shuffled borders.      usage: overlap.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
from nce import OUT
from bnet2 import pairs2
W = 7500
rng = np.random.default_rng(0)


def counts(e, x, y, lo=-300, hi=600):
    """lag = (time of the spike in y) + W - (time of the spike in x), same unit, in samples; also for different units"""
    t, u = e['t'], e['u']
    same, diff = np.zeros(hi - lo, int), np.zeros(hi - lo, int)
    for a, b in zip(x, y):
        ta, ua, tb, ub = t[a], u[a], t[b], u[b]
        i, k = (ta >= W - hi), (tb >= 0) & (tb < hi)
        if not i.any() or not k.any():
            continue
        d = tb[k][:, None].astype(int) + W - ta[i][None].astype(int)
        s = ub[k][:, None] == ua[i][None]
        ok = (d >= lo) & (d < hi)
        same += np.bincount(d[ok & s] - lo, minlength=hi - lo)
        diff += np.bincount(d[ok & ~s] - lo, minlength=hi - lo)
    return same, diff


for m in ('mice1', 'mice2'):
    for j in (1, 2, 3, 4):
        e = np.load(OUT / f'ev_{m}_{j}.npz')
        e = {k: e[k] for k in ('t', 'u')}
        q = pairs2(m, j, 'g3h')
        q = q[0] if isinstance(q, tuple) else q
        q = np.asarray(q)
        q = q if q.shape[0] == 5 else q.T
        x, y = q[0].astype(int), q[1].astype(int)
        lo = -300
        s, d = counts(e, x, y)
        s0, d0 = counts(e, x, rng.permutation(y))
        i = np.argsort(s)[::-1][:3]
        c = lambda h, a, b: int(h[a - lo:b - lo].sum())
        print(f'{m} {j}: {len(x)} known borders; latest spike {int(e["t"].max())}; same unit, most common lags {[(int(k + lo), int(s[k])) for k in i]}, shuffled maximum {int(s0.max())}')
        print('   same unit, lag 0-3 ms in 0.25 ms steps, known :', [c(s, a, a + 8) for a in range(0, 96, 8)])
        print('   same unit, lag 0-3 ms in 0.25 ms steps, shuffled:', [c(s0, a, a + 8) for a in range(0, 96, 8)])
        i = np.argsort(d)[::-1][:3]
        print(f'   different units, most common lags {[(int(k + lo), int(d[k])) for k in i]}, median {int(np.median(d[300:]))}, shuffled maximum {int(d0.max())}', flush=True)
