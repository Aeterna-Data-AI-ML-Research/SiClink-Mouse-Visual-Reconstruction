"""EXP266: how large and how varied are the real Task 4 responses against those of training characters? Signal variance between shapes per direction (variance of the means minus the trial noise of a mean),
summed over the response model's 300 directions (each scaled by its trial noise), and the distance of the average response of the set from the average of all training characters.
Beside it what the response model predicts for sorts of practice pictures (variance between pictures, as a share of that of the training characters). A DIAGNOSIS on this computer.      usage: sigsize.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; rng = np.random.default_rng(2)
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); noise, one, Q, P = d['noise'], d['one'], d['Q'], d['P']
z = np.load(T / 'pool.npz'); kind, ink = z['kind'], (z['images'] >= 128).mean((1, 2))
Y = one.mean(1); n2 = noise**2
sr = (Q.var(0) - n2 / 20) / n2; st = (Y.var(0) - n2 / 5) / n2
print(f'{m}: signal variance between shapes, in trial-noise units, summed over 300 directions: real shapes {sr.sum():.1f}, training characters {st.sum():.1f} -> ratio {sr.sum() / st.sum():.2f}; first 20 directions {sr[:20].sum() / st[:20].sum():.2f}, 20-100 {sr[20:100].sum() / st[20:100].sum():.2f}, 100-300 {sr[100:].sum() / st[100:].sum():.2f}')
print(f'   average response of the set against the training average, in units of the spread between training characters (per direction, root mean square): {np.sqrt((((Q.mean(0) - Y.mean(0))**2) / Y.var(0)).mean()):.2f}; for 300 random training characters {np.mean([np.sqrt((((Y[rng.choice(2748, 300, replace=False)].mean(0) - Y.mean(0))**2) / Y.var(0)).mean()) for _ in range(20)]):.2f}')
pv = lambda x: (x.var(0) / n2).sum()
ref = pv(P[:2748])
print(f'   the model predicts for the training characters {ref:.1f} (measured signal {st.sum():.1f}); other sorts as a share of it: ' + ', '.join(f'{k} {pv(P[s]) / ref:.2f}' for k, s in {
    'other font characters': kind == 1, 'light ones (.12-.20)': (kind <= 1) & (ink > .12) & (ink < .20), 'very light (< .14)': (kind <= 1) & (ink < .14), 'heavy (> .24)': (kind <= 1) & (ink > .24), 'cut halves': kind == 2, 'random strokes': kind == 3}.items()))
for name, s in {'light ones (.12-.20)': (kind <= 1) & (ink > .12) & (ink < .20), 'very light (< .14)': (kind <= 1) & (ink < .14)}.items():
    print(f'   predicted average of {name} against the training average (same units): {np.sqrt((((P[s].mean(0) - P[:2748].mean(0))**2) / P[:2748].var(0)).mean()):.2f}')
a = Q[:, :].copy(); h1 = np.load(T / f'f_{m}_6.npz')
