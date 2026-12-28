"""EXP262: which PARTS stand left, right, above, below, around in the real shapes (as layouts.py, one level deeper)? If a program put them together from a list of parts, the same parts must be too frequent for BOTH mice (different shapes, same program).
Shares by EM over the parts of one position (at least 12 light pictures each; likelihood of a part = mean over its pictures), the rest of the characters as one more group. Yardstick: 300 simulated characters.
A DIAGNOSIS on this computer, nothing is fed back.      usage: partsof.py mouse      then: partsof.py both"""
import sys, importlib.util
import numpy as np
from pathlib import Path
D = Path('/tmp/siclink262')
if sys.argv[1] != 'both':
    spec = importlib.util.spec_from_file_location('layouts', Path(__file__).with_name('layouts.py')); Y = importlib.util.module_from_spec(spec); spec.loader.exec_module(Y)
    P, q, allc, cl, ids, OPS, rng, m = Y.P, Y.q, Y.allc, Y.cl, Y.ids, Y.OPS, Y.rng, Y.m
    AR = dict(zip(OPS, [2, 2, 3, 3] + [2] * 8))
    def split(s):                                                       # the parts of the first sign, as strings
        def one(i):
            if i >= len(s): return i
            n = AR.get(s[i], 0); i += 1
            for _ in range(n): i = one(i)
            return i
        o, i = [], 1
        for _ in range(AR[s[0]]): j = one(i); o.append(s[i:j]); i = j
        return o
    import collections
    pos = {'left': (0, 0), 'right': (0, 1), 'top': (1, 0), 'bottom': (1, 1), 'frame': (None, 0)}; out = {}
    lt = np.flatnonzero(cl >= 0); parts = {int(i): split(ids[int(allc[i])]) for i in lt if cl[i] < 12}
    sim = rng.choice(lt, 300); xs = P[sim] + rng.normal(size=(300, 300)).astype('f4')
    def like(q, G, out=None):
        o = []
        for j in G:
            e = Y.ev(q, P[j])
            if out is not None:
                for a in range(0, len(q), 100): e[a:a + 100][((P[out[a:a + 100]][:, None] - P[j][None])**2).sum(-1) < 12] = -1e9
            o.append(Y.L_.lme(e))
        l = np.array(o).T; return np.exp(l - l.max(1, keepdims=True))
    def em(l, w):                                                       # start and light pull: the natural shares w
        pi = w.copy()
        for _ in range(300): r = pi * l; r /= r.sum(1, keepdims=True); pi = (r.sum(0) + 5 * w) / (len(l) + 5)
        return pi
    for name, (g, s) in pos.items():
        mem = collections.defaultdict(list)
        for i in lt:
            if cl[i] == g or (g is None and 4 <= cl[i] < 11): mem[parts[int(i)][s]].append(int(i))
        keys = [k for k, v in mem.items() if len(v) >= (6 if g is None else 12)]; used = set(i for k in keys for i in mem[k])
        G = [np.array(mem[k]) for k in keys] + [np.array([i for i in lt if int(i) not in used])]; n = np.array([len(x) for x in G]); w = n / n.sum()
        pr, ps = em(like(q, G), w), em(like(xs, G, sim), w)
        tr = np.array([np.isin(sim, x).mean() for x in G]); out[name] = (np.array(keys), w, pr, ps, tr)
        e = 300 * (pr[:-1] - w[:-1]); o = np.argsort(-e); print(f'{m} {name:7s} parts {len(keys):3d} | in all {100 * (1 - pr[-1]):.0f}% (natural {100 * (1 - w[-1]):.0f}%) | too many (shapes of 300, natural): ' + ' '.join(f'{keys[i]} {300 * pr[i]:.0f}({300 * w[i]:.0f})' for i in o[:16]) + ' | too few: ' + ' '.join(f'{keys[i]} {300 * pr[i]:.0f}({300 * w[i]:.0f})' for i in o[::-1][:8]), flush=True)
    np.savez(D / f'partsof_{m}.npz', **{f'{k}_{i}': np.asarray(x) for k, v in out.items() for i, x in enumerate(v)})
else:
    a, b = (np.load(D / f'partsof_{m}.npz') for m in ('mice1', 'mice2'))
    for k in ('left', 'right', 'top', 'bottom', 'frame'):
        w = a[f'{k}_1'][:-1]; f = lambda z, i: 300 * (z[f'{k}_{i}'][:-1] - w) ; r = lambda x, y: np.corrcoef(x, y)[0, 1]
        l = lambda z, i: np.log((z[f'{k}_{i}'][:-1] + 1e-4) / (w + 1e-4))
        print(f'{k:7s} real shapes, mouse 1 against mouse 2: excess r = {r(f(a, 2), f(b, 2)):+.2f}, log ratio r = {r(l(a, 2), l(b, 2)):+.2f} | simulated characters (same ones for both mice): {r(f(a, 3), f(b, 3)):+.2f} | excess against log frequency of the part: {r(l(a, 2), np.log(w)):+.2f} {r(l(b, 2), np.log(w)):+.2f}')
        g = (f(a, 2) + f(b, 2)); o = np.argsort(-g)[:24]; print('        most in excess, both together: ' + ' '.join(f'{a[f"{k}_0"][i]} {f(a, 2)[i]:+.0f}{f(b, 2)[i]:+.0f}' for i in o))
