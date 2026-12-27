"""EXP262: simple changes of finished drawings, official OCF, 343 real check characters: average with a second drawing (other picture weights), blur, contrast.      usage: polish.py folder"""
import sys
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
import ocfdiff
from dec import T
L = Path(sys.argv[1])
tr = np.load(T / 'poolxn.npz')['images'][:2748]
half = np.load(T / 'imgw_p1_half.npy')
f = lambda x, y: ocfdiff.fast((np.round(x * 255) / 255).astype('f4').clip(0, 1), y)
for m in ('mice1', 'mice2'):
    z = {o: np.load(L / f'v_{o}_{m}.npz') for o in ('qb', 'q0', 'q1')}
    y = (tr[z['qb']['held_ids']] >= 128).astype('f4')
    b = z['qb']['held'].astype('f4')
    q = np.where(half[:, None, None] == 0, z['q0']['held'], z['q1']['held']).astype('f4')
    s0 = f(b, y)
    print(f'{m}: finished drawing {s0.mean():.2f} (stored {z["qb"]["scores"][1].mean():.2f})')
    V = {'average with the second drawing': (b + q) / 2, 'larger of the two': np.maximum(b, q), 'smaller of the two': np.minimum(b, q)}
    for s in (.4, .7, 1.):
        V[f'blur {s}'] = gaussian_filter(b, (0, s, s))
        V[f'average, blur {s}'] = gaussian_filter((b + q) / 2, (0, s, s))
    for g in (.6, .8, 1.3, 1.8):
        V[f'power {g}'] = b.clip(0, 1)**g
    for n, x in V.items():
        d = f(x, y) - s0
        print(f'   {n:32s} {d.mean():+.2f} +- {d.std() / len(d)**.5:.2f}', flush=True)
