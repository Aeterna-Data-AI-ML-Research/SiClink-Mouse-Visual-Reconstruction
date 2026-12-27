"""EXP262: which sort of practice image explains each real Task 4 shape best? A DIAGNOSIS on this computer, nothing goes back into a model, weight or drawing.
Finer than share.py: for every real shape the single best practice image over the old set and the 24 further families, counted by sort and compared with the number of images of the sort (chance)
and with simulated shapes of each sort (an image of the sort plus noise, the model taken as right; own image left in, so it shows how well the sort would be recognised).
usage: famtop.py mouse"""
import sys
import numpy as np
sys.path.insert(0, '/tmp/siclink262/scripts/exp260_task4')
from dec import T, data
m = sys.argv[1]
d, k0 = data(m, 6, '_famb', 300, .5, None, 'oofu'), np.load(T / 'pool.npz')['kind']
P, kind, names = [d['P']], [k0.astype(int)], []
for f, e in (('fampool', '_fam'), ('fampool2', '_fam2'), ('fampool3', '_fam3')):
    z = np.load(T / f'{f}.npz')
    P.append(np.load(T / f'e_{m}_6{e}.npz')['pred'][2748:].astype('f4') @ d['lin'] + d['off'])
    kind.append(10 + len(names) + z['fam'][2748:])
    names += [str(k) for k in z['names']]
P, kind = np.concatenate(P), np.concatenate(kind)
label = {0: 'known', 1: 'font', 2: 'two halves', 3: 'random strokes', **{10 + i: k for i, k in enumerate(names)}}
K = 20
L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / K)).astype('f8'))).astype('f4')
X = P @ L
s = .5 * (X**2).sum(1)
ok = np.ones(len(X), bool)
ok[d['held']] = False
rng = np.random.default_rng(0)


def top(y):
    l = y @ X.T - s
    l[:, ~ok] = -1e9
    return kind[l.argmax(1)], np.sort(l, 1)[:, -1] - np.sort(l, 1)[:, -2]


r, gap = top(d['Q'] @ L)
n = np.bincount(kind[ok], minlength=max(label) + 1)
print(f'{m}: {len(r)} real shapes, {ok.sum()} practice images; the best image leads the second by {np.median(gap):.1f} nats (median)')
rows = []
for k, nm in label.items():
    a = np.flatnonzero((kind == k) & ok)
    if len(a) == 0:
        continue
    v = rng.choice(a, min(150, len(a)), replace=False)
    q, _ = top(X[v] + rng.normal(size=(len(v), X.shape[1])).astype('f4'))
    rows.append((np.mean(r == k) / (n[k] / n.sum()), nm, np.mean(r == k), n[k] / n.sum(), np.mean(q == k), n[k]))
for e, nm, share, chance, rec, cnt in sorted(rows, reverse=True):
    print(f'   {nm[:40]:40s} best for {share:6.1%} of the real shapes | chance {chance:6.2%} ({cnt:6d} images) | {e:5.1f} times chance | simulated shapes of the sort are recognised as it {rec:4.0%}')

# control: the check characters (real characters the model never saw, their own image is not among the practice images), measured responses with d['K'] repeats
K5 = int(d['K'])
L5 = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / K5)).astype('f8'))).astype('f4')
X5 = P @ L5
l = (d['Y'][d['held']] @ L5) @ X5.T - .5 * (X5**2).sum(1)
l[:, ~ok] = -1e9
c = kind[l.argmax(1)]
print(f'   control, {len(c)} check characters ({K5} repeats, own image left out): best image is ' + ', '.join(f'{nm} {np.mean(c == k):.1%}' for k, nm in label.items() if np.mean(c == k) >= .02))
# the same for real shapes with only the first K5 repeats would need the single trials; instead: the real shapes at the noise level of K5 repeats
l = (d['Q'] @ L5) @ X5.T - .5 * (X5**2).sum(1)
l[:, ~ok] = -1e9
c = kind[l.argmax(1)]
print(f'   real shapes scored at the noise level of {K5} repeats: best image is ' + ', '.join(f'{nm} {np.mean(c == k):.1%}' for k, nm in label.items() if np.mean(c == k) >= .02))

# is the true image among the practice images? Squared distance to the nearest practice image in units of the error model: about 300 +- 25 (the number of directions) if the true image is there and the error model is right
def near(y, Xp, leave=None):
    d2 = (y**2).sum(1)[:, None] - 2 * y @ Xp.T + (Xp**2).sum(1)[None]
    d2[:, ~ok] = 1e9
    own = d2[np.arange(len(y)), leave] if leave is not None else None
    if leave is not None:
        d2[np.arange(len(y)), leave] = 1e9
    return np.sort(d2, 1)[:, 0], own
q = lambda v: ' / '.join(f'{x:.0f}' for x in np.quantile(v, [.02, .1, .25, .5, .75, .9]))
okh = ok.copy(); ok[:] = True
h = d['held']
a, own = near(d['Y'][h] @ L5, X5, h)
print(f'   distance to the nearest practice image, quantiles 2 / 10 / 25 / 50 / 75 / 90%:')
print(f'      check characters ({K5} repeats): to their own image {q(own)} | to the nearest other image {q(a)} | own image nearer than all others {np.mean(own < a):.0%}')
ok[:] = okh
b, _ = near(d['Q'] @ L, X)
print(f'      real shapes (20 repeats): to the nearest practice image {q(b)}')
b5, _ = near(d['Q'] @ L5, X5)
print(f'      real shapes, error model of {K5} repeats: {q(b5)} | below the median own distance of the check characters: {np.mean(b5 < np.median(own)):.1%}, below their 90% point: {np.mean(b5 < np.quantile(own, .9)):.1%}')
