"""EXP262: paired comparison of two drawing runs over all parts (official scores saved by mbr.py).    usage: pairs.py folder nameA nameB [start=best]"""
import sys
from pathlib import Path
import numpy as np
D, A, B = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
st = sys.argv[4] if len(sys.argv) > 4 else 'best'
both = []
for m in ('mice1', 'mice2'):
    a, b, s = [], [], []
    for k in range(8):
        f, h = (D / f'd_{m}_6_{st}x_{n}{k}.npz' for n in (A, B))
        if f.exists() and h.exists():
            x, y = np.load(f), np.load(h)
            assert (x['held_ids'] == y['held_ids']).all()
            a.append(x['scores'][1]), b.append(y['scores'][1]), s.append(x['scores'][0])
    if a:
        n = len(a)
        a, b, s = np.concatenate(a), np.concatenate(b), np.concatenate(s)
        d = b - a
        both.append((a.mean(), b.mean(), d.mean(), d.std() / len(d)**.5))
        print(f'{m}, {n} parts, {len(d)} characters: best practice image {s.mean():.2f} | {A} {a.mean():.2f} | {B} {b.mean():.2f} | difference {d.mean():+.2f} +- {d.std() / len(d)**.5:.2f} | better in {(d > 0).mean():.0%}')
if len(both) == 2:
    z = np.array(both)
    print(f'mean of both mice: {A} {z[:, 0].mean():.2f} | {B} {z[:, 1].mean():.2f} | {z[:, 2].mean():+.2f} +- {(z[:, 3]**2).sum()**.5 / 2:.2f} (leaderboard {z[:, 2].mean() / 2:+.2f})')
