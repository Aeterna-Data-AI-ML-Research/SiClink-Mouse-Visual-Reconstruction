"""EXP259: trial-by-trial succession scores a @ b.T from the big vector files, stored in half precision (memory: a few hundred MB at a time).
usage (from scripts/exp256_order_v2): t1score.py mouse session      writes t1S_{mouse}_{session}.npz: t1 [6800, 6800], order [1360, 1360] and rnd [1360, 1360] = controls on training trials"""
import sys
import numpy as np
D, X = '../../runs/exp259_overnight/', '../../runs/exp256_order_v2/'
m, j = sys.argv[1], int(sys.argv[2])
J = np.load(X + 'joint_t1.npz')['j']
c = [5]
while len(c) < 340:
    c.append(int(J[0][c[-1]]))
z = np.load(D + f't1vec_{m}_{j}.npz')
out = {}
a, b = z['a_t1'], z['b_t1']
out['t1'] = np.concatenate([(a[k:k + 850] @ b.T).astype('f2') for k in range(0, 6800, 850)])
other = np.sort(np.random.default_rng(1).permutation(10992)[:3400])
a1 = a[::5].copy()
del a, b
b = z['b_tr']
out['cross'] = (a1 @ b[other].T).astype('f2')
q = {n: (np.asarray(v)[:, None] * 4 + np.arange(4)).ravel() for n, v in (('order', c), ('rnd', np.random.default_rng(0).permutation(2748)[:340]))}
b = {n: b[i].copy() for n, i in q.items()}
a = z['a_tr']
for n, i in q.items():
    out[n] = (a[i] @ b[n].T).astype('f2')
np.savez(D + f't1S_{m}_{j}.npz', **out)
print(m, j, 'ok', flush=True)
