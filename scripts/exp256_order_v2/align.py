"""EXP256: is training repeat k of a glyph the same moment of the sequence in every session?

If so, repeat k of session a and repeat k of session b share the same previous character, so their 0-40 ms residuals
(repeat minus the glyph's mean) agree. Compares all 4 x 4 repeat pairs across sessions; also asks whether repeats are in time order.
"""
import sys; from pathlib import Path; import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp253_shared_time'))
from drift import load, counts, N
for m in ('mice1', 'mice2'):
    X = []
    for s in range(1, 5):
        d, U = load(m, f'session{s}'); o = np.argsort(d['target'], kind='stable').reshape(N, 4); c = np.sqrt(counts(d, U, [0, 40, 100, 250.]) + .375)[o]
        X.append((c - c.mean((0, 1))) / (c.std((0, 1)) + 1e-3))
        if s == 1: print(m, 'group_ptr', d['group_ptr'][:6], 'file-order repeats, first glyph rows', o[:2].tolist())
    for w, name in enumerate(('0-40', '40-100', '100-250')):
        R = [x[..., w] - x[..., w].mean(1, keepdims=True) for x in X]; A = np.zeros((4, 4)); n = 0
        for a in range(4):
            for b in range(4):
                if a != b: A += np.einsum('gku,glu->kl', R[a], R[b]) / np.sqrt((R[a]**2).sum((0, 2))[:, None] * (R[b]**2).sum((0, 2))[None]); n += 1
        A /= n; print(m, name, 'ms: residual r, repeat k vs repeat l across sessions\n', (1000 * A).round(1), ' diagonal - rest (x1000):', round(1000 * (np.trace(A) / 4 - (A.sum() - np.trace(A)) / 12), 2), ' s.e. ~', round(1000 / np.sqrt(N * 4 * U * n / 2), 2), flush=True)
