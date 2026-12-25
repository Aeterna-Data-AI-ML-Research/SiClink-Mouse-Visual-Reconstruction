import numpy as np
from nce import OUT
J = np.load(OUT / 'joint_t1.npz'); names = [str(n) for n in J['names']]
for r, n in enumerate(names):
    Y = J['post'][r]; Y = Y / Y.sum(2, keepdims=True); o = []
    for t in ('', 'r1', 'r2'):
        L = np.load(OUT / f'passprior{t}_{n}.npz')['ll']; L = L - np.log(np.exp(L).sum(2, keepdims=True)); o.append(round(float((Y * L).sum(2).mean() + np.log(5)), 3))
    print(n, 'nats about the pass: unsupervised drift, relearned 1, relearned 2', o)
