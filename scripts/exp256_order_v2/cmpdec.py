"""EXP264: two decodes of the same trials next to each other: cmpdec.py mouse OLD NEW -> share with the same character, certainty; for rehearsal decodes (true characters known) also the paired difference."""
import sys
import numpy as np
from nce import OUT
from passchain import G
m, a, b = sys.argv[1:4]; R = []
for j in range(1, 5):
    x, y = (np.load(OUT / f'gaps_{q}_{m}_{j}.npz') for q in (a, b)); n = len(x['gap']); assert n == len(y['gap'])

    def best(z): P = np.zeros((n, G), 'f4'); np.add.at(P, (np.arange(n)[:, None].repeat(z['gap'].shape[1], 1), z['gap'] % G), z['p']); return P.argmax(1), P.max(1)
    (c, p), (d, q) = best(x), best(y); R.append((n, (c == d).mean(), p.mean(), q.mean(), p[c != d].mean() if (c != d).any() else 0, q[c != d].mean() if (c != d).any() else 0))
    print(f'{m} recording {j}: {n} trials, same character {100 * R[-1][1]:.1f}%, certainty {R[-1][2]:.3f} -> {R[-1][3]:.3f}; where they differ {R[-1][4]:.2f} -> {R[-1][5]:.2f}', x.files, x['gap'].shape, y['gap'].shape)
