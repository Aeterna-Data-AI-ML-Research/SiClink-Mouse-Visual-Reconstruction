"""EXP266: the real Task 4 responses vary only a third as much between shapes as training characters do in the finer directions (20-100), for any ink (slopeink.py). Do the TRIALS of one shape scatter more than the
trials of one training character there (as they would if every repeat showed the picture a little shifted or changed)? Trial variance within a shape / character per band of directions, in the units of the
training trial noise (1 = as in training), and the signal between shapes per band. A DIAGNOSIS on this computer.      usage: trialvar.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; rng = np.random.default_rng(1)
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); one, Q = d['one'], d['Q']
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz'); W = e['W']; P0 = e['pred'].astype('f4') @ W; c = P0[:2748].mean(0)
ev, V = np.linalg.eigh(np.cov((P0[::3] - c).T)); V = np.ascontiguousarray(V[:, ::-1][:, :300]); te = (f['te'].astype('f4') @ W - c) @ V
vt = ((one - one.mean(1, keepdims=True))**2).sum((0, 1)) / (2748 * 4)                 # trial variance per direction, training
vr = ((te - te.mean(1, keepdims=True))**2).sum((0, 1)) / (300 * 19)
v5 = np.mean([((te[:, s] - te[:, s].mean(1, keepdims=True))**2).sum((0, 1)) / (300 * 4) for s in (rng.permutation(20)[:5] for _ in range(20))], 0)
bands = {'1-20': slice(0, 20), '21-100': slice(20, 100), '101-300': slice(100, 300)}
print(f'{m}: trial variance of the new shapes against the training characters, by band of directions: ' + ', '.join(f'{k} {vr[s].sum() / vt[s].sum():.3f}' for k, s in bands.items()) + ' | from 5 of the 20 repeats: ' + ', '.join(f'{k} {v5[s].sum() / vt[s].sum():.3f}' for k, s in bands.items()))
sr = (Q.var(0) - vr / 20) / vt; Y = one.mean(1); st = (Y.var(0) - vt / 5) / vt
print('   signal between shapes, real against training: ' + ', '.join(f'{k} {sr[s].sum():.1f} / {st[s].sum():.1f} = {sr[s].sum() / st[s].sum():.2f}' for k, s in bands.items()))
# the same in the raw space: per unit totals and per unit time courses (125 or 68 units x 12 steps)
tr_, te_ = f['tr'].astype('f4'), f['te'].astype('f4'); U = tr_.shape[2] // 12
def sig(x):
    K = x.shape[1]; n = ((x - x.mean(1, keepdims=True))**2).sum((0, 1)) / (len(x) * (K - 1)); return x.mean(1).var(0) - n / K, n
for name, g in (('unit totals', lambda x: x.reshape(len(x), x.shape[1], U, 12).sum(3) if True else x), ('time course inside the units (total removed)', lambda x: (x.reshape(len(x), x.shape[1], U, 12) - x.reshape(len(x), x.shape[1], U, 12).mean(3, keepdims=True)).reshape(len(x), x.shape[1], -1))):
    try:
        (s1, n1), (s2, n2) = sig(g(tr_)), sig(g(te_)); print(f'   raw responses, {name}: signal between shapes real / training {s2.sum() / s1.sum():.2f}; trial variance real / training {n2.sum() / n1.sum():.3f}')
    except Exception as ex: print('   raw split failed:', ex)
