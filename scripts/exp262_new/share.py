"""EXP262: how many real shapes belong to sorts that the old practice set lacks? A DIAGNOSIS on this computer, nothing goes back into a model, weight or drawing (the weights of the wide set were fixed before).
Gain of a shape = log2 of the average likelihood over the wide set minus the same over the old set. Simulated shapes of every family (own image left out) say what the gain would be if ALL shapes were of that family;
the real mean gain then gives the share.       usage: share.py mouse [enc=_GX...] uses pool.npz + fampool1-3 with models u1-u4"""
import sys
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, '/tmp/siclink262/scripts/exp260_task4')
from dec import T, data
m, t20 = sys.argv[1], {'mice1': 3.5, 'mice2': 3.5}[sys.argv[1]]
d, k0 = data(m, 6, '_famb', 300, .5, None, 'oofu'), np.load(T / 'pool.npz')['kind']
P, kind, names = [d['P']], [k0], []
for f, e in (('fampool', '_fam'), ('fampool2', '_fam2'), ('fampool3', '_fam3')):
    z = np.load(T / f'{f}.npz')
    P.append(np.load(T / f'e_{m}_6{e}.npz')['pred'][2748:].astype('f4') @ d['lin'] + d['off'])
    kind.append(10 + len(names) + z['fam'][2748:])
    names += [str(k) for k in z['names']]
P, kind = np.concatenate(P), np.concatenate(kind)
wo = np.array([1, 1, 1, .5] + [0] * 30, 'f8')
n = np.bincount(kind, minlength=34)
wa, tot = wo.copy(), (wo * n).sum()
wa[10:30], wa[30:] = .02 * tot / n[10:30], .1 * tot / n[30:]
wo, wa = wo[kind], wa[kind]
wo[d['held']] = wa[d['held']] = 0
wo, wa = np.log((wo / wo.sum()).clip(1e-300)), np.log((wa / wa.sum()).clip(1e-300))
rng = np.random.default_rng(0)
f = np.load(T / f'f_{m}_6.npz')
label = {0: 'known', 1: 'font', 2: 'two halves', 3: 'random strokes', **{10 + i: k for i, k in enumerate(names)}}
for K in (20,):
    L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / K)).astype('f8'))).astype('f4')
    X = P @ L
    s = .5 * (X**2).sum(1)
    for t in (1., t20):
        def gain(y, own=None):
            l = (y @ X.T - s) / t
            if own is not None:
                l[np.arange(len(y)), own] = -1e9
            return (logsumexp(l + wa, 1) - logsumexp(l + wo, 1)) / np.log(2)
        r = gain(d['Q'] @ L)
        G = {}
        for k, nm in label.items():
            a = np.flatnonzero((kind == k) & (wa > -600))
            v = rng.choice(a, min(100, len(a)), replace=False)
            G[k] = gain(X[v] + rng.normal(size=(len(v), 300)).astype('f4'), v)
        o = np.concatenate([G[1], G[2]])
        print(f'{m} {K} repeats, temperature {t}: real shapes gain {r.mean():+.2f} +- {r.std() / len(r)**.5:.2f} bits (median {np.median(r):+.2f}, above 1: {(r > 1).mean():.0%}, above 3: {(r > 3).mean():.0%})')
        for k, nm in label.items():
            g = G[k]
            p = (r.mean() - o.mean()) / (g.mean() - o.mean()) if k > 2 and g.mean() - o.mean() > .3 else np.nan
            print(f'   all of the sort {nm[:36]:36s} {g.mean():+.2f} (above 1: {(g > 1).mean():.0%}, above 3: {(g > 3).mean():.0%})' + (f' | share that explains the real gain {p:.0%}' if p == p else ''))
