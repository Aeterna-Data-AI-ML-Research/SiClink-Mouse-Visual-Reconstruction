"""EXP259: which of the 340 Task 1 names are still close calls after t1swap.py? For every group: the score lost by the whole one-to-one matching when its present name is forbidden.
Read only, writes nothing.      usage: t1close.py [w1=.25 w2=.2]"""
import sys
import numpy as np
opt = dict(q.split('=') for q in sys.argv[1:])
sys.argv = [sys.argv[0]]
from gallery import *
Z = np.load(OUT / 't1_order.npz')
A = [np.load(OUT / f'third_{m}.npz')['L'].astype('f8') for m in M]
S = float(opt.get('w1', .25)) * A[0] + float(opt.get('w2', .2)) * A[1]
same = [c for c in range(300, C) if any((im[c] == im[k]).all() for k in range(300))]
S[:, same] = -1e6
gal = Z['gal']
J = S.copy()
J[:, :300] += 1e4
now = J[np.arange(340), gal].sum()
r, c = lsa(-J)
print('matching differs from the stored names in', int((c != gal).sum()), 'groups, score gain', round(float(J[r, c].sum() - now), 3))
D = S - S.max(1, keepdims=True)
print('known groups whose own best candidate is another one:', [(ch[gal[g]], ch[int(D[g].argmax())], round(float(-D[g, gal[g]]), 1)) for g in range(300) if D[g].argmax() != gal[g]])
rows = []
for g in range(340):
    if g < 300 and np.partition(D[g], -2)[-2] < -6 and D[g].argmax() == gal[g]:
        continue
    K_ = J.copy()
    K_[g, gal[g]] = -1e7
    r, c = lsa(-K_)
    ch2 = np.flatnonzero(c != gal)
    rows.append((now - K_[r, c].sum(), g, ' '.join(f'{ch[gal[q]]}->{ch[c[q]]}' for q in ch2)))
rows.sort()
print('close calls (loss of the best other solution, in nats):')
for l, g, t in rows[:22]:
    print(f'   {ch[gal[g]]} ({"known" if g < 300 else "rare"}) {l:.2f}: {t}')
p = np.array([1 / (1 + np.exp(-r[0])) for r in rows])
print('expected number of wrong names, if the scores are honest:', round(float((1 - p).sum()), 2))
