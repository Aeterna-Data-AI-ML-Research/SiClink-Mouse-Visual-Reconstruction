"""EXP253: which units and time windows make repeat a resemble repeat a-1 of the same glyph in mouse 1, session 4?"""
import numpy as np
from drift import load, counts, N
for m, s in (('mice1', 'session4'), ('mice1', 'session1')):
    d, U = load(m, s); o = np.argsort(d['target'], kind='stable').reshape(N, 4)
    c = counts(d, U, [0, 40, 240, 250.])[o].astype('f8')           # glyph, repeat, unit, window (early / main / late)
    print(m, s, 'mean spikes per trial by window', c.sum(2).mean((0, 1)).round(1))
    full = c.sum(3); v = full.reshape(-1, U).var(0); top = np.argsort(-v)[:6]
    print('  units with most variance', top.tolist(), (v[top] / v.sum()).round(3).tolist(), 'mean', full.reshape(-1, U).mean(0)[top].round(2).tolist(), 'max', full.reshape(-1, U).max(0)[top].tolist())
    for name, x, y in (('main vs main', c[..., 1], c[..., 1]), ('main vs early', c[..., 1], c[..., 0])):
        x, y = x - x.mean((0, 1)), y - y.mean((0, 1))
        r = lambda x, y: np.array([[(x[:, a] * y[:, b]).sum() / np.sqrt((x[:, a]**2).sum() * (y[:, b]**2).sum()) for b in range(4)] for a in range(4)]).round(3)
        print('  ', name, r(x, y).tolist())
        z = lambda q: q / (q.std((0, 1)) + 1e-9)
        print('   ', 'each unit scaled equally', r(z(x), z(y)).tolist())
    # do repeats of a glyph sit at related file positions?
    k = np.diff(o, axis=1); print('   file-position gaps between successive repeats: mean', k.mean(0).round(0), 'sd', k.std(0).round(0), flush=True)
