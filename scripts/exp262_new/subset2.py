"""EXP262: is a clear SUBSET of the real shapes made of two simple whole parts (slotdiag.py, all 305 x 305 pairs in all places at once)? For every shape: evidence of the pairs minus evidence of the light practice pictures.
Share a of the subset by maximum likelihood from the two yardsticks: true random pairs, and ordinary characters with the same strokes.      A DIAGNOSIS on this computer, nothing is fed back.      usage: subset2.py mouse      Second form: which sort has the same distribution as the real shapes?"""
import sys
import numpy as np
import slotdiag as s
from slotdiag import d, q, W, C, mc, tr, blank, rng, score, D, m, grp, parts, FR
P = np.asarray(d['P'][np.sort(rng.choice(np.flatnonzero(d['ink'] < .22), 60000, replace=False))]) * W; H = np.array([x[:4] for x in grp]); lay = H[:, 1]
def lme(e, t=1.5): x = e.max(1); return x + t * np.log(np.exp((e - x[:, None]) / t).mean(1))
def adv(x, own=None):
    le, be, ar = score(x); y = x * W; out = []
    for a in range(0, len(y), 50):
        e = y[a:a + 50] @ P.T - .5 * (P**2).sum(1)
        if own is not None: e[((P[None] - own[a:a + 50][:, None] * W)**2).sum(-1) < 12] = -1e9
        out.append(e)
    e = np.concatenate(out); c = .5 * ((s.c0)**2).sum(); L = np.stack([lme(le[:, lay == l]) for l in range(3)], 1); y0 = y @ s.c0 - c; L = L + y0[:, None]; return L.max(1) - lme(e), L.argmax(1), be, ar       # both evidences against the empty response
import importlib
T = '/tmp/siclink260/'; u = np.load(D / f'up_e/lin_{m}.npz'); G = {}; lab, fam, ink = d['lab'], d['fam'], d['ink']; n = 150
for f in ('rare', 'GlyphWiki', 'strokes out', 'first strokes', 'halves', 'new pairs', 'framed'): j = np.sort(rng.choice(np.flatnonzero((lab == fam.index(f)) & (ink > .13) & (ink < .19)), n, replace=False)); G[f] = np.asarray(d['P'][j])
for pool, tag, mod in (('poolpg3', '_pg3', 'programs3'), ('poolpg2', '_pg2', 'programs2'), ('poolpg4', '_pg4', 'programs4')):
    X = (np.load(T + f'e_{m}_6{tag}.npz')['pred'][2748:].astype('f4') @ u['lin'] + u['off']) @ d['L']; code = np.load(T + f'{pool}.npz')['code'][2748:]; PR = importlib.import_module(mod).PROG
    for w_ in (('chr', 'cmp', 'smp', 'whole') if mod == 'programs3' else ('all',) if mod == 'programs2' else ('stack', 'box', 'gw')): k = np.flatnonzero(np.isin(code, [p for p, x in enumerate(PR) if w_ == 'all' or w_ in x])); G[f'{mod[8:]} {w_}'] = X[rng.choice(k, n, replace=False)]
qt = lambda x: ' '.join(f'{v:5.1f}' for v in np.quantile(x, (.05, .25, .5, .75, .95))); real = adv(q)[0]; print(f'{m}: pairs minus practice pictures, nats, quantiles 5 25 50 75 95%:\n   {"REAL":16s} {qt(real)}', flush=True)
from scipy.stats import ks_2samp
for k, v in G.items(): r = adv(v + rng.normal(size=v.shape).astype('f4'), v)[0]; print(f'   {k:16s} {qt(r)}   difference to the real ones: KS {ks_2samp(real, r).statistic:.2f} (p {ks_2samp(real, r).pvalue:.3f})', flush=True)
