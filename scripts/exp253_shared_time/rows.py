"""EXP253: are rows of different files aligned, e.g. by a shared shuffle? Compare evoked responses row by row."""
import numpy as np
from drift import load, counts, N
E = np.linspace(40, 250, 6)


def feats(d, U, rows=None):
    c = np.sqrt(counts(d, U, E) + .375)
    c = c.reshape(len(c), -1)
    c = (c - c.mean(0)) / (c.std(0) + 1e-6)
    return c if rows is None else c[rows]


def r(a, b):
    return round(float((a * b).sum(1).mean() / np.sqrt((a**2).sum(1).mean() * (b**2).sum(1).mean())), 4)


pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
for m in ('mice1', 'mice2'):
    D = [load(m, f'session{s}') for s in range(1, 5)]
    U = D[0][1]
    tr = [d['target'] for d, _ in D]
    print(m, 'train targets equal at the same row', [round(float((tr[a] == tr[b]).mean()), 4) for a, b in pairs])
    Q = [load(m, f'session{s}', 'test', 'task3')[0] for s in range(1, 5)]
    print('  first sample ids', [str(q['sample_ids'][0]) for q in Q])
    Z = [feats(q, U) for q in Q]
    p = np.random.default_rng(0).permutation(N)
    print('  test row k vs row k', [r(Z[a], Z[b]) for a, b in pairs], 'reversed', r(Z[0], Z[1][::-1]), 'shuffled', r(Z[0], Z[1][p]))
    for lag in (1, 2):
        print('  within a file, row k vs row k +', lag, [r(z[:-lag], z[lag:]) for z in Z])
    A = [feats(d, U, np.argsort(d['target'], kind='stable').reshape(N, 4)[:, 0]) for d, _ in D[:2]]
    print('  reference: same glyph, single trials from two sessions', r(*A), flush=True)
