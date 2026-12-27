"""EXP262: the list of parts, estimated with drawn combinations (structure.py: 51 first parts x the 220 characters with the fewest strokes, two weights, predictions _6_st) instead of real characters (partsof.py).
EM over first part x second part (independent), started from equal shares, all other practice pictures as one more group. Do both mice pick the same second parts? Yardsticks: 300 shapes simulated from 20 / 220 second parts, true picture struck out by leaving out its weight.
A DIAGNOSIS on this computer, nothing is fed back.      usage: partlist.py mouse      then: partlist.py both"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4')); sys.path.insert(0, str(R / 'scripts/exp262_new'))
D = Path('/tmp/siclink262'); N = 2748
from structure import PARTS, U
cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:220]
if sys.argv[1] != 'both':
    from dec import T, data
    m = sys.argv[1]; rng = np.random.default_rng(0)
    d = data(m, 6, '_famb', 300, .5, None, 'oofu'); Q, noise = d['Q'].astype('f4'), d['noise']
    D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / 5)
    l_, q_ = np.linalg.eigh(C0); L = np.linalg.cholesky(np.linalg.inv(D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_ + np.diag(noise**2 / 20))).astype('f4')
    u = np.load(D / f'up_e/lin_{m}.npz'); X = (np.load(T / f'e_{m}_6_st.npz')['pred'][N:].astype('f4') @ u['lin'] + u['off']) @ L; code = np.load(T / 'poolst.npz')['code'][N:]
    part, bold, sec = code // 1000, code % 1000 >= 500, code % 500; K = len(PARTS)
    P = np.load(D / f'up_b/b_{m}.npz')['P'].astype('f4') @ L; lab = np.load(D / 'up_b/b_img.npz')['lab']; other = P[(lab != 10)]; other = other[rng.choice(len(other), 120000, replace=False)]
    ev = lambda q, W: (q @ W.T - .5 * (W**2).sum(1)) / 1.5
    def run(name, q, out=None):
        e, eo = ev(q, X), ev(q, other)
        if out is not None: e[np.arange(len(q)), out] = -1e9; e[np.arange(len(q)), np.where(bold[out], out, out)] = -1e9
        top = np.maximum(e.max(1), eo.max(1))[:, None]; lo = np.exp(eo - top).mean(1); T_ = np.zeros((len(q), K, 220), 'f4')
        np.add.at(T_.transpose(1, 2, 0), (part, sec), np.exp(e - top).T / 2)
        a, b, g = np.full(K, 1 / K), np.full(220, 1 / 220), .5
        for _ in range(200):
            j = T_ * a[None, :, None] * b[None, None]; s = j.sum((1, 2)); z = g * s / (g * s + (1 - g) * lo); r = j * (z / s.clip(1e-30))[:, None, None]
            g = z.mean(); a = r.sum((0, 2)) + .5 / K; a /= a.sum(); b = r.sum((0, 1)) + 2 / 220; b /= b.sum()
        o = np.argsort(-b); ent = np.exp(-(b * np.log(b)).sum())
        print(f'   {name:34s} share made this way {g:.0%} | effective number of second parts {ent:.0f}, of first parts {np.exp(-(a * np.log(a)).sum()):.0f} | second: ' + ' '.join(f'{cs[i]}{300 * g * b[i]:.0f}' for i in o[:28]) + ' | first: ' + ' '.join(f'{PARTS[i][0]}{300 * g * a[i]:.0f}' for i in np.argsort(-a)[:16]), flush=True)
        return a, b, g
    print(m); a, b, g = run('REAL', Q @ L)
    for name, S in (('simulated, 20 second parts', rng.choice(220, 20, replace=False)), ('simulated, all 220', np.arange(220))):
        i = rng.choice(np.flatnonzero(np.isin(sec, S)), 300); r = run(name, X[i] + rng.normal(size=(300, 300)).astype('f4'), i)
        if len(S) == 20: print('        true parts found among the first 20:', len(set(np.argsort(-r[1])[:20]) & set(S)))
    i = rng.choice(np.flatnonzero((lab <= 1)), 300); run('simulated, ordinary characters', P[i] + rng.normal(size=(300, 300)).astype('f4'))
    np.savez(D / f'partlist_{m}.npz', a=a, b=b, g=g)
else:
    x, y = (np.load(D / f'partlist_{m}.npz') for m in ('mice1', 'mice2')); st = np.arange(220)
    print('second parts, mouse 1 against mouse 2: r =', round(float(np.corrcoef(np.log(x['b']), np.log(y['b']))[0, 1]), 2), round(float(np.corrcoef(x['b'], y['b'])[0, 1]), 2), '| first parts', round(float(np.corrcoef(np.log(x['a']), np.log(y['a']))[0, 1]), 2))
    g = np.sqrt(x['b'] * y['b']); print('   both: ' + ' '.join(f'{cs[i]}{100 * x["b"][i]:.1f}/{100 * y["b"][i]:.1f}' for i in np.argsort(-g)[:40])); g = np.sqrt(x['a'] * y['a']); print('   both: ' + ' '.join(f'{PARTS[i][0]}{100 * x["a"][i]:.1f}/{100 * y["a"][i]:.1f}' for i in np.argsort(-g)[:25]))
