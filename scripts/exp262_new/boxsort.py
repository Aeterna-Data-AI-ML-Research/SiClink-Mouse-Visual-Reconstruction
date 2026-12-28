"""EXP262: which SORT of pictures do the boxes (and the shapes open below) of the real shapes come from? Evidence of a sort = mean likelihood over its boxes (corrected error, temperature 1.5), summed over the shapes that are boxes for certain (boxes.py).
Yardstick: boxes simulated from every sort, the true picture struck out (nobody draws exactly like the hosts) and left in.      A DIAGNOSIS on this computer, nothing is fed back.      usage: boxsort.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; D = Path('/tmp/siclink262'); N = 2748; rng = np.random.default_rng(0)
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); Q, noise = d['Q'].astype('f4'), d['noise']
D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / 5)
l_, q_ = np.linalg.eigh(C0); L = np.linalg.cholesky(np.linalg.inv(D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_ + np.diag(noise**2 / 20))).astype('f4')
z = np.load(D / 'up_b/b_img.npz'); lab, fam = z['lab'].astype(int), [str(x) for x in z['fam']]; P = np.load(D / f'up_b/b_{m}.npz')['P'].astype('f4') @ L
s = np.load(D / f'layout_{m}.npz'); by, lay = s['by'], s['lay']; code = np.load(T / 'poolst.npz')['code'][N:]
f2 = lab.copy(); fr = np.flatnonzero(lab == fam.index('framed')); f2[fr[code % 1000 >= 500]] = 90; f2[lab == 1] = 0
SORT = {'ordinary': 0, 'rare': fam.index('rare'), 'GlyphWiki': fam.index('GlyphWiki'), 'new pairs': fam.index('new pairs'), 'strokes out': fam.index('strokes out'), 'framed, thin': fam.index('framed'), 'framed, bold': 90}
TT = 1.5
def lme(a): x = a.max(-1, keepdims=True); return x[..., 0] + np.log(np.exp(a - x).mean(-1))
def ev(q, W): return (q @ W.T - .5 * (W**2).sum(1)) / TT
for g, name in ((1, 'closed box'), (2, 'open below')):
    J = {k: np.flatnonzero((lay == g) & (f2 == v)) for k, v in SORT.items()}; J = {k: v for k, v in J.items() if len(v) >= 20}
    A = np.flatnonzero(by[:, g] > .8); q = Q[A] @ L
    def row(n, q, out=None):
        o = []
        for j in J.values():
            e = ev(q, P[j])
            if out is not None: e[((P[out][:, None] - P[j][None])**2).sum(-1) < 12] = -1e9
            o.append(lme(e))
        o = np.array(o); o = o - o.max(0); w = o.argmax(0)
        print(f'      {n:26s} ' + ' | '.join(f'{k[:12]} {v.mean():6.2f} ({(w == i).sum():2d})' for i, (k, v) in enumerate(zip(J, o))))
    print(f'{m}, {name}: {len(A)} real shapes; pictures', {k: len(v) for k, v in J.items()}, '| mean evidence relative to the best sort of each shape (number of shapes where it is the best)')
    row('REAL', q)
    for k, j in J.items():
        i = rng.choice(j, 60); row('sim. ' + k + ', true out', P[i] + rng.normal(size=(60, 300)).astype('f4'), i)
