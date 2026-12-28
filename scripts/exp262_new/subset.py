"""EXP262: is a clear SUBSET of the real shapes made of two simple whole parts (slotdiag.py, all 305 x 305 pairs in all places at once)? For every shape: evidence of the pairs minus evidence of the light practice pictures.
Share a of the subset by maximum likelihood from the two yardsticks: true random pairs, and ordinary characters with the same strokes.      A DIAGNOSIS on this computer, nothing is fed back.      usage: subset.py mouse"""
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
i = np.flatnonzero(~tr)[:300]; pair = adv(C[i] + blank + rng.normal(size=(len(i), 300)).astype('f4')); z = np.load(D / f'strokes_{m}.npz')['W'][:29628]; a = np.flatnonzero(z > 0); j = np.sort(rng.choice(a, 300, p=z[a] / z[a].sum())); own = np.asarray(d['P'][j]); chrs = adv(own + rng.normal(size=(300, 300)).astype('f4'), own); real = adv(q)
qt = lambda x: ' '.join(f'{v:5.1f}' for v in np.quantile(x, (.05, .25, .5, .75, .95))); print(f'{m}: pairs minus practice pictures, nats, quantiles 5 25 50 75 95%:\n   REAL       {qt(real[0])}\n   true pairs {qt(pair[0])}\n   characters {qt(chrs[0])}')
from scipy.stats import gaussian_kde
f1, f0 = gaussian_kde(pair[0]), gaussian_kde(chrs[0]); r = real[0]; g = np.linspace(0, 1, 101); ll = [np.log(x * f1(r) + (1 - x) * f0(r) + 1e-9).sum() for x in g]; b = int(np.argmax(ll)); ok = g[np.array(ll) > max(ll) - 1.92]; print(f'   share of whole-part pairs {g[b]:.2f} (95%: {ok[0]:.2f} to {ok[-1]:.2f}); fit of the mixture: ' + ' '.join(f'{v:.2f}' for v in [np.mean(r < t) - (g[b] * np.mean(pair[0] < t) + (1 - g[b]) * np.mean(chrs[0] < t)) for t in np.quantile(r, (.1, .25, .5, .75, .9))]))
w = g[b] * f1(r) / (g[b] * f1(r) + (1 - g[b]) * f0(r)); print(f'   shapes that belong to the subset for certain (>90%): {(w > .9).sum()}, layouts of these {np.bincount(real[1][w > .9], minlength=3)} (beside, above, frame); of all real {np.bincount(real[1], minlength=3)}')
K = len(parts); o = np.argsort(-w)[:24]; t = []
for k in o: g_ = int(real[2][k].argmax()); a_, l_, e_, _ = H[g_]; v = int(real[3][k, g_]); t.append(f"#{k}:{FR[e_] if l_ == 2 else parts[v // K]}{'|/o'[l_]}{parts[v % K]}")
print('   best pairs of the surest: ' + ' '.join(t)); np.save(D / f'subset_{m}.npy', w)
