"""EXP262: visible TRAITS of the 300 new Task 4 shapes of a mouse, read from the measured responses by linear decoders learned on training characters (5 repeats each, cross-checked on left-out characters): ink, box, stroke thickness, share of
horizontal / vertical / slanted edges, symmetry left-right and top-bottom, number of separate pieces and of closed holes, ink per quarter, ink in the middle, density of the busiest place.
The mean of a trait over the 300 shapes, corrected for shrinkage of the decoder (slope of decoded on true value among left-out characters), in units of the spread among training characters; and the spread of the true values (attenuation corrected).
A DIAGNOSIS on this computer; nothing is fed back.      usage: traits.py mouse"""
import sys
import numpy as np
from pathlib import Path
from scipy import ndimage as nd
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]
rng = np.random.default_rng(2)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
f = np.load(T / f'f_{m}_6.npz')
Ztr = (f['tr'].astype('f4').reshape(-1, f['tr'].shape[2]) @ d['lin']).reshape(2748, 5, -1) + d['off']
Zte = (f['te'].astype('f4').reshape(-1, f['te'].shape[2]) @ d['lin']).reshape(300, 20, -1) + d['off']
I = np.load(T / 'pool.npz')['images']
kind = np.load(T / 'pool.npz')['kind']
z = np.load('/tmp/siclink262/gwn/gw_kept.npz')
so = np.load('/tmp/siclink262/so/gw_kept.npz')


def traits(X):
    B = X >= 128
    out = {}
    out['ink'] = B.mean((1, 2))
    r, c = B.any(2), B.any(1)
    out['height'], out['width'] = 64 - r.argmax(1) - r[:, ::-1].argmax(1), 64 - c.argmax(1) - c[:, ::-1].argmax(1)
    per = (B[:, 1:] != B[:, :-1]).sum((1, 2)) + (B[:, :, 1:] != B[:, :, :-1]).sum((1, 2))
    out['stroke thickness'] = 2 * B.sum((1, 2)) / per
    F = nd.gaussian_filter(X.astype('f4'), (0, 1, 1))
    gy, gx = np.gradient(F, axis=(1, 2))
    a = np.mod(np.arctan2(gy, gx), np.pi)                                    # direction of the edge normal
    w = np.hypot(gy, gx)
    s = w.sum((1, 2))
    out['horizontal strokes'] = (w * (np.abs(a - np.pi / 2) < np.pi / 8)).sum((1, 2)) / s
    out['vertical strokes'] = (w * ((a < np.pi / 8) | (a > 7 * np.pi / 8))).sum((1, 2)) / s
    out['slanted strokes'] = 1 - out['horizontal strokes'] - out['vertical strokes']
    cc = lambda A, C_: ((A - A.mean((1, 2), keepdims=True)) * (C_ - C_.mean((1, 2), keepdims=True))).sum((1, 2)) / np.sqrt(((A - A.mean((1, 2), keepdims=True))**2).sum((1, 2)) * ((C_ - C_.mean((1, 2), keepdims=True))**2).sum((1, 2)))
    out['symmetry left-right'], out['symmetry top-bottom'] = cc(F, F[:, :, ::-1]), cc(F, F[:, ::-1])
    P = np.pad(B, ((0, 0), (2, 2), (2, 2)))
    out['separate pieces'] = np.array([nd.label(x, np.ones((3, 3)))[1] for x in P], 'f4')
    out['closed holes'] = np.array([nd.label(~x)[1] - 1 for x in P], 'f4')
    y, x_ = np.mgrid[:64, :64]
    n = B.sum((1, 2))
    out['ink left - right'] = ((B * (x_ < 32)).sum((1, 2)) - (B * (x_ >= 32)).sum((1, 2))) / n
    out['ink top - bottom'] = ((B * (y < 32)).sum((1, 2)) - (B * (y >= 32)).sum((1, 2))) / n
    out['ink in the middle'] = (B * (np.abs(x_ - 31.5) < 11) * (np.abs(y - 31.5) < 11)).sum((1, 2)) / n
    out['empty column gap'] = np.array([max([0] + [len(q) for q in ''.join('0' if v else '1' for v in x.any(0)[12:52]).split('0')]) for x in B], 'f4')
    out['busiest place'] = nd.uniform_filter(B.astype('f4'), (0, 13, 13)).max((1, 2))
    return out


tr = traits(I[:2748])
names = list(tr)
V = np.stack([tr[n] for n in names], 1).astype('f8')
mu, sd = V.mean(0), V.std(0)
V = (V - mu) / sd
ref = {}
for n, X in (('light font', I[(kind == 1) & (np.abs((I >= 128).mean((1, 2)) - .172) < .012)]), ('all font', I[kind == 1]), ('new pairs', z['images']), ('strokes out', so['images'])):
    t = traits(X[rng.choice(len(X), min(2500, len(X)), replace=False)])
    ref[n] = (np.stack([t[k] for k in names], 1) - mu) / sd
X5 = Ztr.mean(1)
fold = rng.permutation(2748) % 6
def fit(X, Y, lam):
    mx = X.mean(0); A = X - mx
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]) * np.trace(A.T @ A) / A.shape[1], A.T @ (Y - Y.mean(0))), mx, Y.mean(0)
D = np.zeros_like(V)
for k in range(6):
    W, a, b = fit(X5[fold != k], V[fold != k], .3)
    D[fold == k] = (X5[fold == k] - a) @ W + b
slope = (D * V).mean(0) / (V**2).mean(0)
r = np.array([np.corrcoef(D[:, i], V[:, i])[0, 1] for i in range(len(names))])
resid = (D - V * slope).var(0)
W, a, b = fit(X5, V, .3)
S5 = np.stack([Zte[i, rng.choice(20, 5, replace=False)].mean(0) for i in range(300)])
Dr = (S5 - a) @ W + b
D20 = (Zte.mean(1) - a) @ W + b
print(f'{m}: trait, decoder correlation on left-out characters | REAL SHAPES mean +- error, spread (training = 0, 1) | light font characters, all font, new pairs, strokes out: mean, spread')
for i in np.argsort(-r):
    me, er = D20[:, i].mean() / slope[i], Dr[:, i].std() / slope[i] / 300**.5
    sp = np.sqrt(max(Dr[:, i].var() - resid[i], 0)) / slope[i]
    print(f'   {names[i]:20s} r {r[i]:.2f} | {me:+.2f} +- {er:.2f}, {sp:.2f} | ' + ' | '.join(f'{n} {v[:, i].mean():+.2f}, {v[:, i].std():.2f}' for n, v in ref.items()))

# control: measured LIGHT training characters through the same decoders (left out of their fold): decoded mean against the true mean
li = np.argsort(np.abs(V[:, names.index('ink')] - D20[:, names.index('ink')].mean() / slope[names.index('ink')]))[:300]
li = li if len(li) else np.arange(300)
low = np.argsort(D[:, names.index('ink')])[:300]
print('control, 300 training characters with the ink of the real shapes / the 300 lightest by decoded ink: decoded mean (true mean)')
bias = {}
for i in np.argsort(-r):
    bias[i] = D[li, i].mean() / slope[i] - V[li, i].mean()
    print(f'   {names[i]:20s} {D[li, i].mean() / slope[i]:+.2f} ({V[li, i].mean():+.2f}) / {D[low, i].mean() / slope[i]:+.2f} ({V[low, i].mean():+.2f})   real {D20[:, i].mean() / slope[i]:+.2f}, less the bias at this ink {D20[:, i].mean() / slope[i] - bias[i]:+.2f}')
# every family of pictures there is
want = np.array([D20[:, i].mean() / slope[i] - bias[i] for i in range(len(names))])
err = np.array([(Dr[:, i].std() / slope[i])**2 / 300 + .15**2 for i in range(len(names))])**.5
fams = {}
for f_ in ('fampool', 'fampool2', 'fampool3'):
    zf = np.load(T / f'{f_}.npz')
    for i, n in enumerate(zf['names']):
        fams[str(n)] = zf['images'][zf['fam'] == i]
lm = (I >= 128).mean((1, 2))
fams['known, light'] = I[(kind <= 1) & (lm < .16)]
fams['known, very light'] = I[(kind <= 1) & (lm < .135)]
fams['halves'] = I[kind == 2]
fams['random strokes'] = I[kind == 3]
fams['rare, light'] = (lambda q: q[(q >= 128).mean((1, 2)) < .16])(np.load(R / 'runs/exp262/cloud20/plango.npz')['images'])
g = np.load('/tmp/siclink262/gw/gw_kept.npz')
nm = np.array([str(x).split('-')[0] if not str(x).startswith('u') else ('u2ff' if str(x).startswith('u2ff') else 'u') for x in g['name']])
gi = g['images']
for n in ('u2ff', 'cdp', 'zihai', 'toki', 'koseki', 'gt', 'twedu'):
    fams['GW ' + n] = gi[nm == n]
for c in ('lr', 'tb', 'in'):
    fams['new ' + c] = z['images'][np.array([str(x).startswith('new-' + c) for x in z['name']])]
for c in ('so1-', 'so2-', 'so3-', 'so4-', 'so101-'):
    fams['strokes ' + c] = so['images'][np.array([str(x).startswith(c) for x in so['name']])]
use = [i for i in range(len(names)) if r[i] > .3]
res = []
for n, X in fams.items():
    if len(X) < 40:
        continue
    t = traits(X[rng.choice(len(X), min(600, len(X)), replace=False)])
    v = (np.stack([t[k] for k in names], 1).mean(0) - mu) / sd
    res.append((float((((v - want) / err)[use]**2).mean()**.5), n, v))
res.sort(key=lambda q: q[0])
print('families by the distance of their trait means to the real shapes (typical error 1): ' + ', '.join(f'{n} {q:.1f}' for q, n, _ in res))
print(f'{"trait":20s} {"REAL":>6s} ' + ' '.join(f'{n[:11]:>11s}' for _, n, _ in res[:8]))
for i in np.argsort(-r):
    print(f'{names[i]:20s} {want[i]:+6.2f} ' + ' '.join(f'{v[i]:+11.2f}' for _, _, v in res[:8]))
