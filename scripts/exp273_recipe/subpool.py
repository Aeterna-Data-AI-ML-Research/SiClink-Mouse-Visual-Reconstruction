"""EXP273: a sub-pool of the 149 building programs (poolpr.npz, numbers 1 to 149) with its predictions, laid out as every pool (2,748 training pictures first), so that
exp271_parts/pairstates.py ... prior=flat dry=1 can say how the real shapes take these pictures alone. No recording is read.      usage: subpool.py name prog,prog,...   -> /tmp/siclink260/pool<name>.npz, e_<mouse>_6_<name>.npz"""
import sys
import numpy as np
D = '/tmp/siclink260/'; name, progs = sys.argv[1], [int(v) for v in sys.argv[2].split(',')]
z = np.load(D + 'poolpr.npz'); code = z['code']; k = np.r_[np.arange(2748), np.flatnonzero(np.isin(code, progs) & (np.arange(len(code)) >= 2748))]
np.savez(D + f'pool{name}.npz', images=z['images'][k], code=code[k])
for m in ('mice1', 'mice2'): np.savez(D + f'e_{m}_6_{name}.npz', pred=np.load(D + f'e_{m}_6_pr.npz')['pred'][k])
print(name, {p: int((code[k][2748:] == p).sum()) for p in progs})
