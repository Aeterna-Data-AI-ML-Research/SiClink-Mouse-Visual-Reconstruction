"""EXP262: real shapes that are far nearer to ONE candidate than to all others and still do not fit it (misfit above 1.2): variants of that picture? For each: the five best clearly different candidates, and how the real shapes lie to each other
(distance of two measured averages in units of the noise of two 20-trial averages: 1 = the same picture).      A DIAGNOSIS on this computer, nothing is fed back.      usage: anchor.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; D = Path('/tmp/siclink262')
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, Q = d['P'], d['noise'], d['Q']
D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / 5)
l_, q_ = np.linalg.eigh(C0); E = D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_; L = np.linalg.cholesky(np.linalg.inv(E + np.diag(noise**2 / 20)))
e = np.load(D / f'exactfix_{m}.npz')
# pairs of real shapes
k = 100; z = Q[:, :k] / (noise[:k] * np.sqrt(2 / 20)); dd = ((z[:, None] - z[None])**2).mean(-1); np.fill_diagonal(dd, 9e9)
o = np.argsort(dd.min(1)); s = set()
print(f'{m}: nearest pairs of real shapes (1 = same picture; {k} directions):')
n = 0
for i in o:
    j = int(dd[i].argmin())
    if (j, i) in s: continue
    s.add((i, j)); n += 1
    print(f'   #{i}-#{j} {dd[i, j]:.2f} | best candidates {e["who"][i]} (misfit {e["misfit"][i]:.2f}, margin {e["margin"][i]:.0f}) / {e["who"][j]} ({e["misfit"][j]:.2f}, {e["margin"][j]:.0f})')
    if n == 14: break
# measured training characters as reference: how close are different characters of the training set (5 trials: scaled noise)?
y = d['Y'][:, :k] / (noise[:k] * np.sqrt(2 / 5)); g = np.random.default_rng(0).permutation(2748)[:300]; c = ((y[g][:, None] - y[g][None])**2).mean(-1); np.fill_diagonal(c, 9e9)
print('   nearest neighbour, median: real shapes', np.median(dd.min(1)).round(2), '| 300 training characters (5 trials)', np.median(c.min(1)).round(2))
for i in (275, 9) if m == 'mice1' else ():
    q = Q[i] @ L; x = P @ L; t = ((q - x)**2).sum(1) / 300; b = np.argsort(t)[:8]
    print(f'   #{i}: nearest of the practice set', [(int(a), round(float(t[a]), 2)) for a in b], '| distance to the other of the pair', round(float(dd[275, 9]), 2))
    p0 = 1257; r = (Q[i] - P[p0]) / np.sqrt(np.diag(E) + noise**2 / 20); print('       rest against that character, strongest directions', [(int(a), round(float(r[a]), 1)) for a in np.argsort(-np.abs(r))[:8]], '| size of the shape / of the character', round(float(np.linalg.norm(Q[i, :30]) / np.linalg.norm(P[p0, :30])), 2), '| cosine', round(float(Q[i, :30] @ P[p0, :30] / np.linalg.norm(Q[i, :30]) / np.linalg.norm(P[p0, :30])), 3))
    print('       measured training character itself: cosine', round(float(d['Y'][p0, :30] @ Q[i, :30] / np.linalg.norm(d['Y'][p0, :30]) / np.linalg.norm(Q[i, :30])), 3), 'size', round(float(np.linalg.norm(Q[i, :30]) / np.linalg.norm(d['Y'][p0, :30])), 2))
