"""EXP262: slotdiag.py with controls: how well do the pairs of whole parts explain (a) the real shapes, (b) ordinary characters of the same stroke counts, (c) random pairs? Misfit of the best picture per direction (1 = as good as the true one),
share of the shapes for which pairs / ordinary pictures have the better mean evidence, and what is chosen.      A DIAGNOSIS on this computer, nothing is fed back.      usage: slotdiag2.py mouse"""
import sys
import numpy as np
import slotdiag as s
from diag import em, D
q, rng, d, m = s.q, s.rng, s.d, s.m; no = lambda n: rng.normal(size=(n, 300)).astype('f4'); H = np.array([x[:4] for x in s.grp])
P = np.asarray(d['P'][np.sort(rng.choice(np.flatnonzero((d['ink'] < .22) & np.isin(d['lab'], [0, 1] + [i for i, f in enumerate(d['fam']) if f in ('rare', 'GlyphWiki', 'halves')])), 80000, replace=False))])
z = np.load(D / f'strokes_{m}.npz')['W']; i0 = np.flatnonzero(d['lab'] <= 1); a = np.flatnonzero(z[:len(i0)] > 0); ch = np.asarray(d['P'][np.sort(i0[rng.choice(a, 300, p=z[a] / z[a].sum())])])
i = np.flatnonzero(~s.tr)[:300]; ra = s.C[i] + s.blank
def one(name, x, out=None):
    le, be, ar = s.score(x); y = x * s.W - s.c0; g = be.argmax(1); mis = ((y**2).sum(1) - 2 * be.max(1)) / 300
    e = np.concatenate([x[k:k + 50] @ P.T - .5 * (P**2).sum(1) for k in range(0, len(x), 50)])
    if out is not None:
        for k in range(len(x)): e[k][((P[:, :20] - out[k, :20])**2).sum(1) < .5] = -1e9
    mo = ((x**2).sum(1) - 2 * e.max(1)) / 300; mx = e.max(1); lo = mx + 1.5 * np.log(np.exp((e - mx[:, None]) / 1.5).mean(1)) - .5 * (x**2).sum(1); lw = np.max(le, 1) - .5 * (y**2).sum(1); pi = em(le / 1.5)
    f = lambda c, n: {k: round(100 * float(pi[H[:, c] == j].sum())) for j, k in enumerate(n)}
    print(f'{name:34s} best pair: misfit {np.median(mis):.2f} (below 1.15: {np.mean(mis < 1.15):.0%}) | best ordinary picture: misfit {np.median(mo):.2f} (below 1.15: {np.mean(mo < 1.15):.0%}) | pairs better in mean evidence: {np.mean(lw > lo):.0%}, median lead {np.median(lw - lo):+.1f} | drawing {f(0, ("skel", "font", "bold"))} layout {f(1, ("beside", "above", "frame"))}', flush=True); return pi, be, ar, mis, mo
out = {}
for n, x, o in (('REAL', q, None), ('characters, same strokes', ch + no(300), ch), ('random pairs', ra + no(len(ra)), None)):
    pi, be, ar, mis, mo = one(m + ' ' + n, x, o)
    for l in range(2):
        t = np.zeros((7, 7)); [t.__setitem__((h[2], h[3]), t[h[2], h[3]] + p) for h, p in zip(H, pi) if h[1] == l]; print(f'      {("beside", "above")[l]}: end of A ' + ' '.join(f'{1000 * v:.0f}' for v in t.sum(1)) + ' | start of B ' + ' '.join(f'{1000 * v:.0f}' for v in t.sum(0)))
    fr = pi[H[:, 1] == 2].reshape(2, -1).sum(0); print('      frames: ' + ' '.join(f'{s.FR[k]}{1000 * fr[k]:.0f}' for k in np.argsort(-fr)[:10])); out[n] = mis
