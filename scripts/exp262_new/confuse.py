"""EXP262: which SORT are the new Task 4 shapes, when the true picture itself is NOT among the candidates (endless variety)? The earlier yardstick had the truth in the set and so could not confirm a sort with endless variants.
Candidates: training / font / made-up (practice set), rare Unicode (plango.py), GlyphWiki, new part pairs (gwpairs.py), strokes out 1 .. 4 and exchanged (strokeout.py). For 400 shapes simulated from every sort (20 repeats, model error, noise)
with the true picture struck out: sort of the best image and its evidence. The table of sorts (truth -> best) is then fitted to the real shapes: mixture by EM. Check: known mixtures of simulated shapes.
The candidates of a sort are thinned to the same number (12,000), so that size does not matter.      A DIAGNOSIS on this computer; nothing is fed back.      usage: confuse.py mouse"""
import sys
import time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m = time.time(), sys.argv[1]
rng = np.random.default_rng(8)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], d['held'], d['Q']
M = P.shape[1]
kind = np.load(T / 'pool.npz')['kind']
D = Path('/tmp/siclink262')
g = lambda p: np.load(p).astype('f4')
S = {'known': P[kind <= 1], 'halves': P[kind == 2], 'random strokes': P[kind == 3], 'rare Unicode': g(R / f'runs/exp262/cloud20/hvP_{m}_0.npy')}
nm = np.load(D / 'gw/gw_kept.npz')['name']
X = g(D / f'gw/gwP_{m}.npy')
S['GlyphWiki built'] = X[np.char.startswith(nm, 'u2ff')]
S['GlyphWiki other'] = X[~np.char.startswith(nm, 'u2ff')]
nm, X = np.load(D / 'gwn/gw_kept.npz')['name'], g(D / f'gwn/gwP_{m}.npy')
for k, n in (('new-lr', 'new left+right'), ('new-tb', 'new top+bottom'), ('new-in', 'new frame')):
    S[n] = X[np.char.startswith(nm, k)]
nm, X = np.load(D / 'so/gw_kept.npz')['name'], g(D / f'so/gwP_{m}.npy')
for k, n in (('so1-', '1 stroke out'), ('so2-', '2 out'), ('so3-', '3 out'), ('so4-', '4 out'), ('so101-', '1 exchanged')):
    S[n] = X[np.char.startswith(nm, k)]
names = list(S)
C = np.concatenate([S[n][rng.permutation(len(S[n]))[:12000]] for n in names])
lab = np.concatenate([np.full(min(len(S[n]), 12000), i) for i, n in enumerate(names)])
size = np.bincount(lab)
K = 20
A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K)).astype('f4')
XA = C @ A
h = .5 * (XA * C).sum(1) - np.log(12000 / size[lab]).astype('f4')          # small sorts get the same total weight


def best(q, truth=None):
    out = np.zeros((len(q), len(names)), 'f4')
    for i in range(0, len(q), 100):
        e = q[i:i + 100].astype('f4') @ XA.T - h
        if truth is not None:
            e[np.arange(len(e)), truth[i:i + 100]] = -1e9
        for s in range(len(names)):                                         # summed evidence of a sort, not only its best image
            z = e[:, lab == s] / 1.0
            a = z.max(1, keepdims=True)
            out[i:i + 100, s] = (a[:, 0] + np.log(np.exp(z - a).sum(1)))
    return out


sim = lambda idx: C[idx] + rng.normal(size=(len(idx), M)).astype('f4') @ H.T + rng.normal(size=(len(idx), M)).astype('f4') * noise / K**.5
E = []
for s in ([] if 'control' in sys.argv else range(len(names))):
    i = rng.choice(np.flatnonzero(lab == s), 400, replace=False)
    E.append(best(sim(i), i))
E = np.stack(E) if E else None                                                             # truth, shape, sort
Er = best(Q)

# controls: LIGHT ordinary and rare characters (the real shapes are light, and so are pictures without some strokes); measured check characters
Ik, Ir = (np.load(T / 'pool.npz')['images'][kind <= 1] >= 128).mean((1, 2)), (np.load(R / 'runs/exp262/cloud20/plango.npz')['images'] >= 128).mean((1, 2))
Iso = (np.load(D / 'so/gw_kept.npz')['images'] >= 128).mean((1, 2))
def outside(X_, i):                                                         # truth given by its own response; struck out by hand: candidates equal to it
    q = X_[i] + rng.normal(size=(len(i), M)).astype('f4') @ H.T + rng.normal(size=(len(i), M)).astype('f4') * noise / K**.5
    t = np.array([np.abs(C - X_[j]).max(1).argmin() for j in i])
    ok = np.array([np.abs(C[a_] - X_[j]).max() < 1e-3 for a_, j in zip(t, i)])
    return best(q, np.where(ok, t, len(C) - 1))
so_ = [names.index(n) for n in ('1 stroke out', '2 out', '3 out', '4 out', '1 exchanged')]
CT = {}
for nme, X_, ik in (('known, ink .14-.18', S['known'], np.flatnonzero((Ik > .14) & (Ik < .18))), ('known, ink .16-.19', S['known'], np.flatnonzero((Ik > .16) & (Ik < .19))), ('rare, ink .14-.18', S['rare Unicode'], np.flatnonzero((Ir > .14) & (Ir < .18)))):
    CT[nme] = outside(X_, rng.choice(ik, 300, replace=False))
CT['REAL SHAPES'] = best(Q)
print(f'{m}: share landing in the five stroke sorts: ' + ', '.join(f'{k} {np.isin(v.argmax(1), so_).mean():.0%}' for k, v in CT.items()) + ' | summed evidence of the stroke sorts minus the best other sort: ' + ', '.join(f'{k} {(v[:, so_].max(1) - np.delete(v, so_, 1).max(1)).mean():+.2f}' for k, v in CT.items()), flush=True)
if 'control' in sys.argv:
    sys.exit()
conf = np.stack([np.bincount(E[s].argmax(1), minlength=len(names)) / 400 for s in range(len(names))])
real = np.bincount(Er.argmax(1), minlength=len(names)) / 300
print(f'{m} | {time.time() - t0:.0f}s\n{"":18s}' + ' '.join(f'{n[:9]:>9s}' for n in names) + '   (sort of the largest summed evidence; rows: true sort, true picture struck out)')
for s, n in enumerate(names):
    print(f'{n:18s}' + ' '.join(f'{x:9.0%}' for x in conf[s]))
print(f'{"REAL SHAPES":18s}' + ' '.join(f'{x:9.0%}' for x in real))


def em(cnt, it=3000):
    w = np.full(len(names), 1 / len(names))
    for _ in range(it):
        r = w[:, None] * (conf + 1e-3)
        w = (r / r.sum(0) * cnt).sum(1); w /= w.sum()
    return w


w = em(real)
print('mixture that explains the real shapes: ' + ', '.join(f'{names[i]} {w[i]:.0%}' for i in np.argsort(-w) if w[i] > .02))
bs = np.stack([em(np.bincount(Er.argmax(1)[rng.integers(300, size=300)], minlength=len(names)) / 300, 400) for _ in range(30)])
print('   10% to 90% over redrawn shapes: ' + ', '.join(f'{names[i]} {np.quantile(bs[:, i], .1):.0%}-{np.quantile(bs[:, i], .9):.0%}' for i in np.argsort(-w) if np.quantile(bs[:, i], .9) > .05))
for s in ('known', '2 out', 'rare Unicode'):
    k = names.index(s)
    v = em(np.bincount(E[k][:200].argmax(1), minlength=len(names)) / 200, 400)
    print(f'   check, shapes simulated from {s}: ' + ', '.join(f'{names[i]} {v[i]:.0%}' for i in np.argsort(-v)[:4]))
# how well does ANY sort explain them: best evidence relative to what a shape of the sort reaches without itself
b = lambda e: e.max(1)
print('   largest summed evidence (higher = better explained), median and 10%: real ' + f'{np.median(b(Er)):.1f} / {np.quantile(b(Er), .1):.1f}; ' + ', '.join(f'{n} {np.median(b(E[s])):.1f} / {np.quantile(b(E[s]), .1):.1f}' for s, n in enumerate(names)))
print(f'   {time.time() - t0:.0f}s')
