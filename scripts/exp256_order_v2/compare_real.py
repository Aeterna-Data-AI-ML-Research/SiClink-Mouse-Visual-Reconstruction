"""EXP259: how do real Task 3 decodes differ? No truth involved. usage: compare_real.py first other [other2 ...]     (names of ctx_{name}_{mouse}_{session}.npy)"""
import sys
import numpy as np
from nce import OUT
names = sys.argv[1:]
for m in ('mice1', 'mice2'):
    for j in range(1, 5):
        C = [np.load(OUT / f'ctx_{n}_{m}_{j}.npy').astype('f4')[:2748] for n in names]
        a = C[0]
        s = a.max(1) > .9
        o = f'{m} session {j}: certainty ' + ' '.join(f'{n} {c.max(1).mean():.3f}' for n, c in zip(names, C)) + ' | same first choice as ' + names[0] + ' '
        for n, c in zip(names[1:], C[1:]):
            assert c.shape == a.shape and np.isfinite(c).all()
            q = c.argmax(1) == a.argmax(1)
            o += f' {n} {q.mean():.3f} (where {names[0]} was certain {q[s].mean():.3f}, {len(set(c.argmax(1)))} different characters)'
        print(o)
