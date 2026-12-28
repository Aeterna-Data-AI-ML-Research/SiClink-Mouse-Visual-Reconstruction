"""EXP262: are the too frequent frames and lines of the real shapes (layouts.py, partsof.py) simply those of characters with FEW STROKES? Stroke counts of Unihan 17 for all font and rare characters.
1. shares of the stroke counts among the real shapes (EM); 2. layouts and parts of the real shapes against real characters weighted to the same stroke counts.
A DIAGNOSIS on this computer, nothing is fed back.      usage: strokesof.py mouse"""
import sys, importlib.util, zipfile
import numpy as np
from pathlib import Path
spec = importlib.util.spec_from_file_location('layouts', Path(__file__).with_name('layouts.py')); Y = importlib.util.module_from_spec(spec); spec.loader.exec_module(Y)
P, q, allc, cl, rng, m, L_, nm = Y.P, Y.q, Y.allc, Y.cl, Y.rng, Y.m, Y.L_, Y.nm
st = {}
with zipfile.ZipFile('/Volumes/pics/kaggle/SiClink/Untitled/.cache_tmp/Unihan-17.0.0.zip') as z:
    for l in z.read('Unihan_IRGSources.txt').decode().splitlines():
        p = l.split('\t')
        if len(p) == 3 and p[1] == 'kTotalStrokes': st[int(p[0][2:], 16)] = int(p[2].split()[0])
s = np.array([st.get(int(c), 0) for c in allc]); s[cl < 0] = 0; ink = L_.ink
B = [(1, 4), (5, 5), (6, 6), (7, 7), (8, 8), (9, 9), (10, 10), (11, 12), (13, 14), (15, 40)]; J = [np.flatnonzero((s >= a) & (s <= b)) for a, b in B]; n = np.array([len(j) for j in J])
def like(q, J, W=None, out=None):
    o = []
    for j in J:
        e = Y.ev(q, P[j])
        if W is not None: e = e + np.log(W[j] / W[j].sum() * len(j))
        if out is not None:
            for a in range(0, len(q), 100): e[a:a + 100][((P[out[a:a + 100]][:, None] - P[j][None])**2).sum(-1) < 12] = -1e9
        o.append(L_.lme(e))
    l = np.array(o).T; return np.exp(l - l.max(1, keepdims=True))
def em(l):
    pi = np.full(l.shape[1], 1 / l.shape[1])
    for _ in range(400): r = pi * l; r /= r.sum(1, keepdims=True); pi = (r.sum(0) + .2) / (len(l) + .2 * len(pi))
    return pi
f = lambda v: ' '.join(f'{a}-{b}:{100 * x:.0f}' for (a, b), x in zip(B, v))
pi = em(like(q, J)); print(f'{m} pictures per stroke count', f(n / n.sum()), '\n   REAL                       ', f(pi), '\n   training characters        ', f([(s[:2748][cl[:2748] >= 0][:, None] == np.arange(a, b + 1)).any(1).mean() for a, b in B]))
i = rng.choice(np.flatnonzero((s > 0) & (s < 9)), 300); print('   simulated from 1-8 strokes ', f(em(like(P[i] + rng.normal(size=(300, 300)).astype('f4'), J, None, i))), '| truth', f([np.isin(i, j).mean() for j in J]))
W = np.zeros(len(s)); 
for j, w in zip(J, pi): W[j] = w / len(j)
JL = [np.flatnonzero((cl == k) & (W > 0)) for k in range(13)]; ref = np.array([W[j].sum() for j in JL]); ref /= ref.sum()
b = np.array([em(like(q, JL, W)[rng.integers(0, 300, 300)]) for _ in range(6)]).std(0); g = lambda v: ' '.join(f'{a} {100 * x:4.1f}' for a, x in zip(nm, v))
print('   layouts, characters of the same stroke counts', g(ref), '\n   layouts, REAL                                ', g(em(like(q, JL, W))), '\n                                             +- ', g(b))
i = rng.choice(len(W), 300, p=W / W.sum()); print('   layouts, simulated, true picture out          ', g(em(like(P[i] + rng.normal(size=(300, 300)).astype('f4'), JL, W, i))), '\n        truth                                    ', g([(cl[i] == k).mean() for k in range(13)]))
np.savez(f'/tmp/siclink262/strokes_{m}.npz', W=W, s=s, cl=cl, pi=pi)
