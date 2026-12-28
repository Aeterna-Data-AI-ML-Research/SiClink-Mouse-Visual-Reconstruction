"""EXP266: where does the signal of the new Task 4 shapes lie that is NOT in the response model's directions? Whitened responses (units x 12 time steps): signal variance between shapes for training characters
and for the new shapes, inside and outside the model's 300 directions; then the directions in which the new shapes vary most against the training characters, described by unit and time step.
Also by half of the session: is a shape's response the same in its first ten and its last ten repeats?      A DIAGNOSIS on this computer.      usage: outside.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T
m = sys.argv[1]
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz'); W = e['W']; P0 = e['pred'].astype('f4') @ W; c = P0[:2748].mean(0)
ev, V = np.linalg.eigh(np.cov((P0[::3] - c).T)); V = np.ascontiguousarray(V[:, ::-1][:, :300])
tr, te = f['tr'].astype('f4') @ W, f['te'].astype('f4') @ W; U = tr.shape[2] // 12
def sig(x):
    K = x.shape[1]; n = ((x - x.mean(1, keepdims=True))**2).sum((0, 1)) / (len(x) * (K - 1)); return x.mean(1).var(0) - n / K, n
(s1, n1), (s2, n2) = sig(tr), sig(te)
print(f'{m}: whitened space, {tr.shape[2]} directions: signal between shapes, training {s1.sum():.1f}, new shapes {s2.sum():.1f} (ratio {s2.sum() / s1.sum():.2f}); trial variance {n1.sum():.0f} / {n2.sum():.0f} (ratio {n2.sum() / n1.sum():.3f})')
(a1, m1), (a2, m2) = sig(tr @ V), sig(te @ V)
print(f'   inside the model\'s 300 directions: training {a1.sum():.1f} ({a1.sum() / s1.sum():.0%} of its signal), new shapes {a2.sum():.1f} ({a2.sum() / s2.sum():.0%}); outside: training {s1.sum() - a1.sum():.1f}, new shapes {s2.sum() - a2.sum():.1f}')
# signal covariance matrices (noise part removed), raw whitened space
def scov(x):
    K = x.shape[1]; mu = x.mean(1); r = (x - mu[:, None]).reshape(-1, x.shape[2]); return np.cov(mu.T) - (r.T @ r) / (len(x) * (K - 1)) / K
S1, S2 = scov(tr), scov(te)
l, B = np.linalg.eigh(S2 - S1); o = np.argsort(-l)[:6]
Wi = np.linalg.pinv(W)                                                   # back to units x time
print('   directions in which the new shapes vary most beyond the training characters (signal there: new / training):')
for j in o:
    b = B[:, j]; raw = (b @ Wi.T) if False else (W @ b); p = (raw.reshape(U, 12)**2); pu, pt = p.sum(1), p.sum(0)
    print(f'      {b @ S2 @ b:6.2f} / {b @ S1 @ b:6.2f} | inside the model\'s directions {((b @ V)**2).sum():.2f} | weight by time step (21 ms each): ' + ' '.join(f'{x:.2f}' for x in pt / pt.sum()) + f' | largest units: ' + ' '.join(f'{u}:{pu[u] / pu.sum():.2f}' for u in np.argsort(-pu)[:4]))
# first ten against last ten repeats: is a shape's mean response stable over its repeats (order of the repeats as stored)?
h1, h2 = te[:, :10].mean(1), te[:, 10:].mean(1); g1, g2 = tr[:, :2].mean(1), tr[:, 3:].mean(1)
cc = lambda a, b: np.corrcoef((a - a.mean(0)).ravel(), (b - b.mean(0)).ravel())[0, 1]
print(f'   new shapes, repeats 1-10 against 11-20: correlation of the means {cc(h1, h2):.3f}; mean difference between the halves (root mean square per direction, in trial-noise units) {np.sqrt(((h1.mean(0) - h2.mean(0))**2).mean()):.3f}; training, repeats 1-2 against 4-5: {cc(g1, g2):.3f}, {np.sqrt(((g1.mean(0) - g2.mean(0))**2).mean()):.3f}')
for r in (0, 4, 9, 14, 19):
    print(f'      repeat {r + 1:2d}: distance of its average over all shapes from the overall average {np.sqrt(((te[:, r].mean(0) - te.mean((0, 1)))**2).mean()):.3f}', end=' |')
print(); print('      training repeats 1..5: ' + ' '.join(f'{np.sqrt(((tr[:, r].mean(0) - tr.mean((0, 1)))**2).mean()):.3f}' for r in range(5)), '| test average against training average:', f'{np.sqrt(((te.mean((0, 1)) - tr.mean((0, 1)))**2).mean()):.3f}')
