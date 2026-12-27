"""EXP262: paired official scores of a variant against qb (complete final set, weights n3), also apart for check characters with a much nearer relative among the rare characters (nearrare.py).      usage: cmprare.py variant [base]"""
import sys
import numpy as np
from pathlib import Path
D = Path('/tmp/siclink262')
B = Path('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/cloud19')
v, base = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'qb'
n = np.load(D / 'nearrare.npz')
g = n['new'] - n['old']
tot = []
for m in ('mice1', 'mice2'):
    a = np.load(D / f'v_{v}_{m}.npz')
    b = np.load((B if base == 'qb' else D) / f'v_{base}_{m}.npz')
    assert (a['held_ids'] == n['held']).all()
    d = a['scores'][1] - b['scores'][1]
    tot.append(d)
    s = lambda k: f'{d[k].mean():+.2f} +- {d[k].std() / max(k.sum(), 1)**.5:.2f} ({k.sum()})'
    print(f'{m}: {base} {b["scores"][1].mean():.2f} -> {v} {a["scores"][1].mean():.2f}, {s(np.ones(len(d), bool))} | rare one nearer by > .05: {s(g > .05)}; similar: {s(np.abs(g) <= .05)}; old set nearer by > .05: {s(g < -.05)}')
t = (tot[0] + tot[1]) / 2
print(f'both mice: {t.mean():+.2f} +- {t.std() / len(t)**.5:.2f}; without the characters with a much nearer rare relative: {t[g <= .05].mean():+.2f} +- {t[g <= .05].std() / (g <= .05).sum()**.5:.2f}')
