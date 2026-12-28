"""EXP262: two practice sets on the SAME simulated shapes, shape by shape (official OCF at the first temperature).      usage: pairsim.py A B [folder=runs/exp262]      A, B: names of mbr.py outputs v_{name}_{mouse}.npz or d_..x_{name}.npz"""
import glob
import sys
import numpy as np
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/'
a, b = sys.argv[1:3]


def load(n, m):
    f = sorted(glob.glob(R + f'cloud?/v_{n}_{m}.npz') + glob.glob(R + f'cloud?/d_{m}_6_bestx_{n}.npz'))
    return np.load(f[-1]) if f else None


tot = {}
for m in ('mice1', 'mice2'):
    x, y = load(a, m), load(b, m)
    if x is None or y is None:
        print(m, 'missing', a if x is None else '', b if y is None else '')
        continue
    keys = [k for k in x.files if k.startswith('simulated') and k in y.files]
    if len(x['held_ids']) == len(y['held_ids']) and (x['held_ids'] == y['held_ids']).all():
        keys = ['scores'] + keys
    for k in keys:
        u, v = x[k][1], y[k][1]
        d = v - u
        nm = 'check characters' if k == 'scores' else k
        print(f'{m} {nm[:44]:44s} {a} {u.mean():6.2f} -> {b} {v.mean():6.2f} | {d.mean():+.2f} +- {d.std(ddof=1) / len(d)**.5:.2f}')
        if k != 'scores':
            tot.setdefault(m, []).append(d.mean())
for m, v in tot.items():
    print(f'{m}: mean over the {len(v)} sorts {np.mean(v):+.2f}')
