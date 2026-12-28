"""EXP262: is a shape drawn badly because the practice set has nothing like it, or because the response says too little? For simulated responses (as in mbr.py): how far the TRUE image would be ahead of the best other practice image (nats),
if it were in the set. Far ahead = the set is too thin, close = the response is the limit.      usage: gap.py mouse pool enc [rep=20,5] [sim=200]      (training recordings and simulation only)"""
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
from dec import T, data
m, pool, enc = sys.argv[1:4]
arg = dict(a.split('=') for a in sys.argv[4:])
d, p = data(m, 6, enc, 300, .5, None, 'oofu'), np.load(T / f'{pool}.npz')
kind, img = p['kind'], (p['images'][:, ::2, ::2] >= 128).reshape(len(p['kind']), -1).astype('f4')
name = 'known,font,recombined,strokes,variants,halves,thirds,strokes 2,-,-'.split(',') + ([str(x) for x in p['names']] if 'names' in p.files else [])
ink = img.sum(1)
for rep in [int(x) for x in arg.get('rep', '20,5').split(',')]:
    L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / rep)).astype('f8')))
    X = (d['P'] @ L).astype('f4')
    s = (X**2).sum(1)
    for q in np.unique(kind):
        a = np.flatnonzero(kind == q)
        v = np.random.default_rng(1).choice(a, min(int(arg.get('sim', 200)), len(a)), replace=False)
        y = X[v] + np.random.default_rng(int(q)).normal(size=(len(v), 300)).astype('f4')
        l = y @ X.T - .5 * s
        own = l[np.arange(len(v)), v].copy()
        l[np.arange(len(v)), v] = -1e9
        b = l.argmax(1)
        i = (img[v] * img[b]).sum(1)
        g = own - l.max(1)
        print(f'{m} rep {rep} {name[q][:38]:38s} true image ahead of the best other by {np.median(g):6.1f} nats (10% {np.quantile(g, .1):6.1f}, 90% {np.quantile(g, .9):6.1f}), first in {np.mean(g > 0):.0%} | overlap with the best other {(i / (ink[v] + ink[b] - i)).mean():.2f}')
