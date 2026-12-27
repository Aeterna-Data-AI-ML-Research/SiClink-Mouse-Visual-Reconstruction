"""EXP262: sharpening of finished drawings, official OCF, 343 real check characters (follows polish.py: every blur loses, a little more contrast gains).      usage: polish2.py folder"""
import sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter, zoom
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
import ocfdiff
from dec import T
L = Path(sys.argv[1])
tr = np.load(T / 'poolxn.npz')['images'][:2748]
f = lambda x, y: ocfdiff.fast((np.round(x * 255) / 255).astype('f4').clip(0, 1), y)
half = np.load(T / 'imgw_p1_half.npy')
for m in ('mice1', 'mice2'):
    z = {o: np.load(L / f'v_{o}_{m}.npz') for o in ('qb', 'q0', 'q1')}
    y = (tr[z['qb']['held_ids']] >= 128).astype('f4')
    b = z['qb']['held'].astype('f4').clip(0, 1)
    s0 = f(b, y)
    q = np.where(half == 0, z['q0']['scores'][1], z['q1']['scores'][1])
    print(f'{m}: {s0.mean():.2f}; pixels between .1 and .9: {((b > .1) & (b < .9)).mean():.3f}, above .9: {(b >= .9).mean():.3f}, ink {b.mean():.3f}; better of the two drawings per character {np.maximum(q, s0).mean():.2f}, scores of the two go together r = {np.corrcoef(q, s0)[0, 1]:.2f}')
    V = {}
    for s in (.6, 1.):
        for a in (.3, .7, 1.5):
            V[f'sharpened, width {s}, strength {a}'] = (b + a * (b - gaussian_filter(b, (0, s, s)))).clip(0, 1)
    for k in (.35, .5, .65):
        V[f'black and white at {k}'] = (b > k).astype('f4')
    for c in (1.5, 3.):
        V[f'contrast {c} around .5'] = ((b - .5) * c + .5).clip(0, 1)
    V['weak ink below .15 removed'] = np.where(b < .15, 0, b)
    V['weak ink below .3 removed'] = np.where(b < .3, 0, b)
    for n, x in V.items():
        d = f(x, y) - s0
        print(f'   {n:36s} {d.mean():+.2f} +- {d.std() / len(d)**.5:.2f}', flush=True)
