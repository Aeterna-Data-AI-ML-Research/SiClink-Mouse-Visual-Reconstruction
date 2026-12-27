"""EXP262: which SORT of shapes are the 300 new Task 4 shapes of a mouse? Compared as a whole set, no single picture is looked for: mean and spread (covariance) of the 300 measured mean responses against
the same for 28 sorts of pictures, simulated with the model error and the noise of 20 repeats. Distance = Frechet distance in the K strongest directions of the predictions (whitened by model error + noise).
Every sort is drawn as 300 pictures, 20 times. Calibration on MEASURED responses: 2,404 training characters with honest predictions, 300 at a time, 5 repeats, against the simulated 'known characters'.
Last: the mixture of sorts whose mean and second moments fit best (non-negative least squares), for the real shapes and, as a check, for sets of measured training characters.
A DIAGNOSIS on this computer; nothing is fed back.      usage: moments.py mouse [K=25]"""
import sys
import time
import numpy as np
from pathlib import Path
from scipy.linalg import sqrtm
from scipy.optimize import nnls
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m = time.time(), sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 25                # moments.py mouse K lists: also today's candidate lists and parts of the known / font characters
rng = np.random.default_rng(7)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, Q = d['P'], d['Y'], d['noise'], d['H'], d['Q']
kind = np.load(T / 'pool.npz')['kind']
M = P.shape[1]
sets = {'known training characters': P[kind == 0], 'other characters of the font': P[kind == 1], 'two halves (practice set)': P[kind == 2], 'random strokes (practice set)': P[kind == 3]}
for f, e in (('fampool', '_fam'), ('fampool2', '_fam2'), ('fampool3', '_fam3')):
    zf = np.load(T / f'{f}.npz')
    X = np.load(T / f'e_{m}_6{e}.npz')['pred'].astype('f4') @ d['lin'] + d['off']
    for i, nm in enumerate(zf['names']):
        sets[str(nm)] = X[zf['fam'] == i]
I = np.load(T / 'pool.npz')['images']
ink = (I >= 128).mean((1, 2))
lists = 'lists' in sys.argv
if lists:
    D = R / 'runs/exp262'
    get = lambda c, k: np.load(D / c / f'hvP_{m}_{k}.npy').astype('f4')
    zc, zs, zo = np.load('/tmp/siclink262/cand.npz'), np.load('/tmp/siclink262/synth.npz'), np.load('/tmp/siclink262/fonts.npz')
    X = get('cloud13', 0)
    sets['LIST Task 1 characters (t1 flag)'] = X[zc['t1'].astype(bool)]
    sets['LIST other rare two-part characters'] = X[~zc['t1'].astype(bool)]
    X = get('cloud13', 1)
    for v in np.unique(zs['variant']):
        for o in np.unique(zs['op'][zs['variant'] == v]):
            sets[f'LIST made-up pairs, style {v}, layout {o}'] = X[(zs['variant'] == v) & (zs['op'] == o)]
    X = get('cloud15', 1)
    for i, nm in enumerate(zo['names']):
        sets[f'LIST table characters in {nm}'] = X[zo['font'] == i]
    zv = np.load(D / 'cloud12/hv_index.npz')['variant']
    st = np.r_[0, np.cumsum(np.bincount(zv))]
    for v in range(6):
        idx = np.sort(rng.choice(np.arange(st[v], st[v + 1]), 2500, replace=False))
        sets[f'LIST halves of training characters, variant {v}'] = np.concatenate([np.load(D / f'cloud12/hvP_{m}_{k}.npy', mmap_mode='r')[idx[idx // 250000 == k] - 250000 * k] for k in np.unique(idx // 250000)]).astype('f4')
    import halves3
    for nm, sel in (('known', kind == 0), ('font', kind == 1)):
        q = np.flatnonzero(sel)
        e = np.quantile(ink[kind == 0], [0, .1, .25, .5, .75, 1]); e[0], e[-1] = 0, 1
        for u in range(5):
            sets[f'PART {nm}, ink {e[u]:.3f} to {e[u + 1]:.3f}'] = P[q[(ink[q] >= e[u]) & (ink[q] < e[u + 1])]]
        c1, c0 = halves3.cut(I[q], 1)[1], halves3.cut(I[q], 0)[1]
        sets[f'PART {nm}, clean left/right cut'] = P[q[c1 <= 2]]
        sets[f'PART {nm}, clean upper/lower cut'] = P[q[(c0 <= 2) & (c1 > 2)]]
        sets[f'PART {nm}, no clean cut'] = P[q[(c0 > 2) & (c1 > 2)]]
        lo = q[ink[q] < e[2]]
        c1, c0 = halves3.cut(I[lo], 1)[1], halves3.cut(I[lo], 0)[1]
        sets[f'PART {nm}, light, clean left/right cut'] = P[lo[c1 <= 2]]
        sets[f'PART {nm}, light, no clean cut'] = P[lo[(c0 > 2) & (c1 > 2)]]
C20 = H @ H.T + np.diag(noise**2 / 20)
W = np.linalg.inv(np.linalg.cholesky(C20)).T                      # x @ W is white under the error of a 20-repeat response
Zs = P[kind == 1] @ W
U = np.linalg.eigh(np.cov(Zs.T))[1][:, ::-1][:, :K]
B = (W @ U).astype('f4')
E20, E5 = B.T @ C20 @ B, B.T @ (H @ H.T + np.diag(noise**2 / 5)) @ B
L20, L5 = np.linalg.cholesky(E20), np.linalg.cholesky(E5)


def fd(a, b):
    ma, mb, ca, cb = a.mean(0), b.mean(0), np.cov(a.T), np.cov(b.T)
    s = sqrtm(ca @ cb).real
    return float(((ma - mb)**2).sum()), float(np.trace(ca + cb - 2 * s))


big = {k: np.concatenate([(x[rng.choice(len(x), min(len(x), 2500), replace=False)] @ B)] ) for k, x in sets.items()}
noisy = lambda x, L: x + rng.normal(size=x.shape) @ L.T


def table(name, real, L, n):
    rows = []
    for k, x in big.items():
        ref = noisy(np.repeat(x, max(1, 2500 // len(x)), 0), L)
        a = fd(real, ref)
        own = [sum(fd(noisy(x[rng.choice(len(x), n, replace=len(x) < n)], L), ref)) for _ in range(3 if lists else 6)]      # what 300 shapes of this very sort give
        rows.append((sum(a) - np.mean(own), sum(a), a[0], np.mean(own), np.std(own), k))
    rows.sort()
    byc = sorted((r[1] - r[2], r[5]) for r in rows)
    print(f'{name}: distance to every sort, minus what {n} shapes of that sort have themselves (0 = the same sort) | {time.time() - t0:.0f}s')
    for r in rows[:16 if lists else 9]:
        print(f'      {r[5]:40s} {r[0]:+7.2f}   (distance {r[1]:.2f}, of it the mean {r[2]:.2f}; own {r[3]:.2f} +- {r[4]:.2f})')
    print('      by the spread alone: ' + ', '.join(f'{k} {v:.1f}' for v, k in byc[:8]))
    print('      ... ' + ', '.join(f'{r[5]} {r[0]:+.1f}' for r in rows[16 if lists else 9:]), flush=True)


def mixture(real, L):
    f = lambda x: np.concatenate([x.mean(0) * 2, ((x.T @ x) / len(x))[np.triu_indices(K)]])
    names = list(big)
    A = np.stack([f(noisy(np.repeat(big[k], max(1, 2500 // len(big[k])), 0), L)) for k in names], 1)
    b = f(real)
    sc = 1 / (np.abs(A).mean(1) + .3)
    big_ = 30.
    w, r = nnls(np.concatenate([A * sc[:, None], big_ * np.ones((1, len(names)))]), np.r_[b * sc, big_])
    o = np.argsort(-w)
    return w / w.sum(), r, [(names[i], w[i] / w.sum()) for i in o if w[i] / w.sum() > .04]


table(f'{m}, REAL new shapes, 20 repeats', Q @ B, L20, 300)
f = np.load(T / f'f_{m}_6.npz')
Z = (f['te'].astype('f4').reshape(-1, f['te'].shape[2]) @ d['lin']).reshape(300, 20, -1) + d['off']
table(f'{m}, REAL new shapes, 5 of their repeats', np.stack([Z[i, rng.choice(20, 5, replace=False)].mean(0) for i in range(300)]) @ B, L5, 300)
s = rng.permutation(2748)
table(f'{m}, control: 300 MEASURED training characters, 5 repeats', Y[s[:300]] @ B, L5, 300)
print(f'mixtures of sorts that fit best (misfit; parts above 4%)')
_, r, p = mixture(Q @ B, L20)
print(f'   real shapes, 20 repeats: misfit {r:.2f}: ' + ', '.join(f'{k} {v:.0%}' for k, v in p))
for t in range(3):
    b_ = rng.choice(300, 300)
    _, r, p = mixture((Q @ B)[b_], L20)
    print(f'      drawn again {t + 1}: misfit {r:.2f}: ' + ', '.join(f'{k} {v:.0%}' for k, v in p))
for t in range(2):
    _, r, p = mixture(Y[s[300 * (t + 1):300 * (t + 2)]] @ B, L5)
    print(f'   control, 300 measured training characters: misfit {r:.2f}: ' + ', '.join(f'{k} {v:.0%}' for k, v in p))
print(f'   {time.time() - t0:.0f}s')
