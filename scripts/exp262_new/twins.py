"""EXP262: near-twins as a measure of how many different parts the program had. Number of pairs among 300 shapes whose responses differ by less than x times the trial noise: real shapes against samples of 300 from real characters (same strokes; by layout as the real ones)
and from programs with short and long lists of parts (predictions + trial noise only; predictions are too much alike, so a sample can only show TOO MANY twins).      A DIAGNOSIS on this computer, nothing is fed back.      usage: twins.py mouse"""
import sys, importlib
import numpy as np
from diag import load, D
from dec import data
T = '/tmp/siclink260/'; m = sys.argv[1]; d = load(m); N = 2748; rng = np.random.default_rng(0); e = data(m, 6, '_famb', 300, .5, None, 'oofu'); Q, ns = e['Q'].astype('f4'), e['noise']; Li = np.linalg.inv(d['L']).astype('f4'); sd = (ns / 20**.5).astype('f4')
c0 = np.mean([1.]); X = {}
z = np.load(D / f'strokes_{m}.npz'); W, s, cl = z['W'], z['s'], z['cl']; rw = np.r_[np.flatnonzero(d['lab'] <= 1), np.flatnonzero(d['lab'] == d['fam'].index('rare'))]; P = lambda i: np.asarray(d['P'][np.sort(i)]) @ Li
X['characters, same strokes'] = lambda: P(rw[rng.choice(len(rw), 300, p=W / W.sum(), replace=False)])
target = {0: .37, 1: .32, 4: .06, 5: .05, 8: .10, 9: .01, 10: .02, 12: .04}
def bylay(): k = rng.choice(list(target), 300, p=np.array(list(target.values())) / sum(target.values())); return P(np.concatenate([rw[rng.choice(np.flatnonzero((cl == a) & (W > 0)), (k == a).sum(), p=W[(cl == a) & (W > 0)] / W[(cl == a) & (W > 0)].sum(), replace=False)] for a in np.unique(k)]))
X['characters, layouts as the real ones'] = bylay
u = np.load(D / f'up_e/lin_{m}.npz')
for pool, tag, mod in (('poolpg2', '_pg2', 'programs2'), ('poolpg3', '_pg3', 'programs3')):
    Y = np.load(T + f'e_{m}_6{tag}.npz')['pred'][N:].astype('f4') @ u['lin'] + u['off']; code = np.load(T + f'{pool}.npz')['code'][N:]; PR = importlib.import_module(mod).PROG
    if mod == 'programs2':
        for st in ('rad1-3', 'rad2-4', 'tab1-3', 'tab4', 'tab5'): X['whole parts ' + st] = lambda Y=Y, code=code, PR=PR, st=st: np.concatenate([Y[rng.choice(np.flatnonzero(code == [i for i, p in enumerate(PR) if p[:3] == ('skel', l, st)][0]), n, replace=False)] for l, n in (('lr', 115), ('tb', 100), ('fr', 85))])
    else:
        for h in ('chr', 'cmp', 'smp'): X['cut parts, ' + h] = lambda Y=Y, code=code, PR=PR, h=h: np.concatenate([Y[rng.choice(np.flatnonzero(code == PR.index((l, h, 'few'))), n, replace=False)] for l, n in (('lr', 115), ('tb', 100), ('fr', 85))])
TH = (1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0)
def count(x): x = x / sd; g = (x**2).sum(1); r = np.sqrt(np.maximum(g[:, None] + g[None] - 2 * x @ x.T, 0) / 600)[np.triu_indices(300, 1)]; return [int((r < t).sum()) for t in TH] + [float(np.median(r))]
print(m, 'pairs closer than', TH, 'x noise; median distance'); print(f'   {"REAL":38s}', count(Q)[:-1], round(count(Q)[-1], 1))
for n, f in X.items(): v = np.array([count(x + rng.normal(size=x.shape).astype('f4') * sd) for x in (f() for _ in range(3))]).mean(0); print(f'   {n:38s}', [round(a) for a in v[:-1]], round(v[-1], 1))
