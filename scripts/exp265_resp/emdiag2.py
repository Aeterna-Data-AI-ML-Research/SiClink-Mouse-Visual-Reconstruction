"""EXP265, diagnosis on the Mac (nothing fed back): how much of the evidence gain of learned kind weights (emdiag.py) comes from one common factor on ALL 149 building programs,
and how much from picking programs? Mean log evidence per shape against the present weights, for a common factor on the programs' pictures (and on the known characters).    usage: emdiag2.py mouse"""
import sys
import numpy as np
from scipy.special import logsumexp
m = sys.argv[1]; z = np.load(f'/tmp/siclink262/kindmass_k4_{m}.npz'); sub, L, n, w0 = z['sub'], z['without'].astype('f8'), z['n'], z['w']
rr = sub >= 50000; keep = ~rr; sub = np.r_[sub[keep], 45000]; L = np.c_[L[:, keep], logsumexp(L[:, rr], 1)]; n = np.r_[n[keep], n[rr].sum()]; w0 = np.r_[w0[keep], w0[rr].sum()]
ok = w0 > 0; sub, L, n, w0 = sub[ok], L[:, ok], n[ok], w0[ok]; lw = np.log(w0 / n)
def ev(l): l = l - logsumexp(l + np.log(n)); return logsumexp(L + l, 1).mean()
base = ev(lw); pr = sub // 1000 == 48; k0 = sub == 0
print(f'{m}: common factor on all building programs (prior share at 1: {np.exp(lw[pr] + np.log(n[pr])).sum() / np.exp(lw + np.log(n)).sum():.3f}):')
print('   ' + ' | '.join(f'x{k} {ev(lw + np.log(k) * pr) - base:+.2f}' for k in (2, 4, 8, 16, 32, 64, 128, 256, 1000)))
print('   known characters: ' + ' | '.join(f'x{k} {ev(lw + np.log(k) * k0) - base:+.2f}' for k in (4, 16, 64, 256)))
best = max(((ev(lw + np.log(a) * pr + np.log(b) * k0) - base, a, b) for a in (8, 16, 32, 64, 128) for b in (1, 4, 16, 64)))
print(f'   both: best {best[0]:+.2f} at programs x{best[1]}, known x{best[2]};   free weights for all 194 kinds gave {dict(mice1=.94, mice2=.82)[m]:+.2f}')
names = {56 + li * 8 + ci * 2 + si: f'parts of characters {l} {c} {s}' for li, l in enumerate(('side by side', 'above each other', 'frame')) for ci, c in enumerate(('chr', 'cmp', 'smp', 'whole')) for si, s in enumerate(('few', 'any'))}
names.update({98 + li * 4 + ti * 2 + di: f'box {l} {t} {d}' for li, l in enumerate(('side by side', 'above', 'frame')) for ti, t in enumerate(('radicals', 'simple chars')) for di, d in enumerate(('font', 'skeleton'))})
grp = {'programs.py (1-16, halves / natural)': (1, 16), 'programs2.py (17-55, skeleton layouts)': (17, 55), 'programs3.py (56-79, parts of characters)': (56, 79), 'programs4.py stack (80-97)': (80, 97), 'programs4.py box (98-109)': (98, 109), 'programs4.py gw, line (110-114)': (110, 114), 'programs5.py (115-149)': (115, 149)}
a = L + lw; post = np.exp(a - logsumexp(a, 1, keepdims=True)).mean(0); prior = np.exp(lw + np.log(n)); prior /= prior.sum()
print('   group of programs: belief / prior share under the present weights (1 = as expected)')
for g, (lo, hi) in grp.items():
    s = pr & (sub % 1000 >= lo) & (sub % 1000 <= hi); print(f'     {g:44s} {post[s].sum() / prior[s].sum():5.2f}   ({int(n[s].sum())} pictures)')
