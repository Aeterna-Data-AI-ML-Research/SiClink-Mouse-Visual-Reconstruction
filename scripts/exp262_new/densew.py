"""EXP262, Dec 27: weights of the large practice set for post.py imgw=, order of pictures: poolxv, bigpool, then rare= poolrr, poolbd, poolnk, poolpr, pooldn. The dense pictures and the pictures of the same kind share the total weight that the kind had before
("dense, same total" of broadgpu_dn.py).   usage: densew.py out_name      -> /tmp/siclink260/imgw_{out_name}.npy"""
import sys
import numpy as np
T, N = '/tmp/siclink260/', 2748
c = {f: np.load(T + f + '.npz')['code'][N:] for f in ('poolrr', 'poolbd', 'poolnk', 'poolpr', 'pooldn')}
g = [np.zeros(len(np.load(T + 'poolxv.npz')['kind']), 'f4'), np.zeros(len(np.load(T + 'bigpool.npz')['fam']) - N, 'f4')]; w = {f: np.zeros(len(v), 'f4') for f, v in c.items()}
for f, a, b in (('poolnk', 1, 1), ('poolnk', 2, 2), ('poolnk', 3, 3), ('poolbd', 1, 4)):
    i, j = c[f] == a, c['pooldn'] == b; v = np.log(i.sum() / (i.sum() + j.sum())); w[f][i] = w['pooldn'][j] = v; print(f'{f} kind {a}: {i.sum()} + {j.sum()} dense, each picture now counts {np.exp(v):.3f}; total before {i.sum()}, now {np.exp(v) * (i.sum() + j.sum()):.0f}')
g = np.concatenate(g + [w[f] for f in ('poolrr', 'poolbd', 'poolnk', 'poolpr', 'pooldn')]); np.save(T + f'imgw_{sys.argv[1]}.npy', g); print(len(g), 'pictures')
