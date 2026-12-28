"""EXP266: is the response model equally right for LIGHT pictures? The real Task 4 shapes are light (ink about .16 by the onset response, psth2.py) and their responses vary less between shapes than those of
training characters (sigsize.py). For the training characters of recording 6, in five groups by ink: measured signal variance between characters, variance of the model's predictions (each character predicted by a
model that never saw it), the slope of measured on predicted, the share explained, and the size of the model's error. Training recordings only.      usage: slopeink.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); noise, one, Q = d['noise'], d['one'], d['Q']; n2 = noise**2; Y = one.mean(1)
e = np.load(T / f'e_{m}_6_famb.npz'); W = e['W']; P0 = e['pred'].astype('f4') @ W; c = P0[:2748].mean(0)
ev, V = np.linalg.eigh(np.cov((P0[::3] - c).T)); V = np.ascontiguousarray(V[:, ::-1][:, :300])
o = np.load(T / f'oofu_{m}.npz'); ids = o['ids']; A = (o['pred'].astype('f4') @ W - c) @ V; B = Y[ids]
ink = (np.load(T / 'pool.npz')['images'][:2748] >= 128).mean((1, 2))[ids]
am, bm = A.mean(0), B.mean(0)
ed = np.quantile(ink, [0, .2, .4, .6, .8, 1])
print(f'{m}: {len(ids)} training characters with out-of-fold predictions; all values summed over 300 directions in trial-noise units')
print('   ink group   measured signal   predicted   slope   explained   error left   | first 20 directions: signal, slope | directions 20-100: signal, slope')
def row(name, k):
    a, b = A[k] - am, B[k] - bm                                   # against the average of ALL characters, as the belief step does
    sig = (b**2).mean(0) - n2 / 5; pv = (a**2).mean(0); cv = (a * b).mean(0)
    f = lambda s: f'{(sig[s] / n2[s]).sum():6.1f}, {cv[s].sum() / pv[s].sum():.2f}'
    g = cv.sum() / pv.sum(); err = (((b - g * a)**2).mean(0) - n2 / 5)
    print(f'   {name:10s} {(sig / n2).sum():10.1f} {(pv / n2).sum():14.1f} {g:9.2f} {1 - (err / n2).sum() / (sig / n2).sum():9.2f} {(err / n2).sum():12.1f}       | {f(slice(0, 20))} | {f(slice(20, 100))}')
for a_, b_ in zip(ed[:-1], ed[1:]):
    k = (ink >= a_) & (ink <= b_); row(f'{ink[k].mean():.3f}', k)
row('all', np.ones(len(ids), bool))
q = Q - bm; sig = (q**2).mean(0) - n2 / 20
print(f'   REAL SHAPES {(sig / n2).sum():9.1f}                                                              | {(sig[:20] / n2[:20]).sum():6.1f}       | {(sig[20:100] / n2[20:100]).sum():6.1f}')
