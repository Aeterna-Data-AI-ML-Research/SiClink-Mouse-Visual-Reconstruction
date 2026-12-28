"""EXP265: the further pictures of the 149 building programs (programs.py to programs5.py run with other seeds, pgenv.py) as one pool: pictures already in the first pool (poolpr.npz) or twice among the new ones are dropped
(same rule as for the first pool: equal after the cut at 128). Program numbers as in poolpr.npz (1 to 149). No recording is read.      usage: mkpr2.py suffix out_folder      -> /tmp/siclink260/poolpr2.npz, out_folder/poolpr2_z.npz (packed, to send back)"""
import sys
import numpy as np
from hashlib import blake2b
D, suf, O = '/tmp/siclink260/', sys.argv[1], sys.argv[2]
h = lambda x: blake2b((x >= 128).tobytes(), digest_size=12).digest()
old = np.load(D + 'poolpr.npz'); tr = old['images'][:2748]; seen = {h(x) for x in old['images'][2748:]}; X, c, k = [], [], 0
for f, n in (('poolpg', 16), ('poolpg2', 39), ('poolpg3', 24), ('poolpg4', 35), ('poolpg5', 35)):
    z = np.load(D + f + suf + '.npz'); J, q = z['images'][2748:], z['code'][2748:]; assert (z['images'][:2748] == tr).all() and q.max() < n; ok = []
    for a, x in enumerate(J):
        v = h(x)
        if v not in seen: seen.add(v); ok.append(a)
    ok = np.array(ok); X.append(J[ok]); c.append(q[ok] + k + 1); print(f, len(J), 'kept', len(ok), 'programs', len(np.unique(q)), flush=True); k += n
X = np.concatenate([tr] + X); c = np.r_[np.zeros(2748, 'i8'), np.concatenate(c)]; ink = (X[2748:] >= 128).mean((1, 2)); b = np.bincount(c[2748:], minlength=150)[1:]
print(X.shape, 'programs', len(np.unique(c)) - 1, 'ink %.3f +- %.3f' % (ink.mean(), ink.std()), 'per program: least', b.min(), 'median', int(np.median(b)), 'most', b.max())
np.savez(D + 'poolpr2.npz', images=X, code=c); np.savez_compressed(O + '/poolpr2_z.npz', images=X[2748:], code=c[2748:])
