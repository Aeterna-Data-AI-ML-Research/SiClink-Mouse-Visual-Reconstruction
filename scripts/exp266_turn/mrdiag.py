"""EXP266: are the new Task 4 shapes real characters shown mirrored, flipped, turned or with swapped halves (mirror.py)? Two readings, 20 repeats:
1. belief by sort: every sort gets equally many pictures of the same ink range (.12 to .20) and the same total weight (as stdiag.py). Yardsticks with the true picture struck out: shapes simulated from each sort.
2. exact match: lead of the best changed picture over the best picture of the practice set; yardsticks: shapes simulated from changed pictures (truth among the candidates) and from ordinary practice characters.
A DIAGNOSIS on this computer (Task 4 test recordings); nothing is fed back.      usage: mrdiag.py mouse"""
import sys, time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m = time.time(), sys.argv[1]
rng = np.random.default_rng(8)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], d['held'], d['Q']
M, K, D = P.shape[1], 20, Path('/tmp/siclink262')
g = lambda p: np.load(p).astype('f4')
z = np.load(T / 'pool.npz'); kind, ip = z['kind'], (z['images'] >= 128).mean((1, 2))
mr, lin = np.load(T / f'e_{m}_6_mr.npz')['pred'].astype('f4'), np.load(D / f'up_e/lin_{m}.npz')
CX = (mr @ lin['lin'] + lin['off'])
zx = np.load(T / 'poolmr.npz'); code, ix = zx['code'], (zx['images'] >= 128).mean((1, 2)); chg, src = code // 100000, code % 100000
chg[code < 0] = -1
print(f'{m}: predictions of the 2,748 training pictures against those of the practice set: correlation {np.corrcoef(CX[:2748].ravel()[::7], P[:2748].ravel()[::7])[0, 1]:.4f}')
zr = np.load(R / 'runs/exp262/cloud20/plango.npz'); ir = (zr['images'] >= 128).mean((1, 2)); CR = g(R / f'runs/exp262/cloud20/hvP_{m}_0.npy')
li = lambda i: (i > .12) & (i < .20)
NAME = {1: 'mirrored', 2: 'upside down', 3: 'quarter left', 4: 'half turn', 5: 'quarter right', 6: 'transposed', 7: 'transp. other', 8: 'swap left-right', 9: 'swap top-bottom'}
S = {'ordinary': P[(kind <= 1) & li(ip)], 'rare Unicode': CR[li(ir)]}
for k, n in NAME.items():
    S[n] = CX[(chg == k) & li(ix)]
names = list(S); n_ = 3000
print('   pictures of a sort:', {k: len(v) for k, v in S.items()}, '| used of each', n_)
C = np.concatenate([S[k][rng.permutation(len(S[k]))[:n_]] for k in names]); lab = np.concatenate([np.full(min(len(S[k]), n_), i) for i, k in enumerate(names)])
Sg = H @ H.T + np.diag(noise**2 / K); A = np.linalg.inv(Sg).astype('f4'); L = np.linalg.cholesky(A.astype('f8')).astype('f4')
W = C @ L; h = .5 * (W**2).sum(1) - np.log(n_ / np.bincount(lab)[lab]).astype('f4')
noisy = lambda c: c + rng.normal(size=c.shape).astype('f4') @ H.T + rng.normal(size=c.shape).astype('f4') * noise / K**.5


def show(n, q, truth=None):
    e = (q.astype('f4') @ L) @ W.T - h
    if truth is not None:
        for a, i in enumerate(truth): e[a, ((W - W[i])**2).sum(1) < 12] = -1e9
    a = e.max(1, keepdims=True)
    s = np.stack([np.log(np.exp(e[:, lab == k] - a).sum(1) + 1e-30) for k in range(len(names))], 1)
    p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    print(f'   {n:28s} ' + ' '.join(f'{v:5.0%}' for v in p.mean(0)) + f' | best evidence {(a[:, 0] - .5 * ((q @ L)**2).sum(1)).mean():.1f}', flush=True)


print('1. belief by sort (rows: what is judged)\n   ' + ' ' * 28 + ' ' + ' '.join(f'{n[:5]:>5s}' for n in names))
show('REAL SHAPES', Q)
for k, n in enumerate(names):
    i = rng.choice(np.flatnonzero(lab == k), 150, replace=False)
    show('simulated: ' + n, noisy(C[i]), i)

# 2. exact match: all changed pictures against the whole practice set
WP, WX = P @ L, CX[2748:] @ L; hp, hx = .5 * (WP**2).sum(1), .5 * (WX**2).sum(1); cg = chg[2748:]


def lead(n, q):
    ql = q.astype('f4') @ L
    ep, ex = ql @ WP.T - hp, ql @ WX.T - hx
    l = ex.max(1) - ep.max(1); b = cg[ex.argmax(1)]
    print(f'   {n:36s} lead of the best changed picture over the best practice picture: mean {l.mean():+6.1f}, median {np.median(l):+6.1f}, share > 0: {np.mean(l > 0):.2f}, > 5: {np.mean(l > 5):.2f} | misfit of the best of all {np.mean(-2 * (np.maximum(ex.max(1), ep.max(1)) - .5 * (ql**2).sum(1))) / M:.2f}'
          f' | best changed picture is: ' + ' '.join(f'{NAME[k][:9]} {np.mean(b == k):.2f}' for k in NAME), flush=True)
    return l


print('2. exact match (candidates: 90,000 changed pictures; practice set: 61,628 pictures)')
lr = lead('REAL SHAPES', Q)
for k, n in NAME.items():
    i = rng.choice(np.flatnonzero(cg == k), 150, replace=False)
    lead('simulated from: ' + n, noisy(CX[2748:][i]))
i = rng.choice(np.flatnonzero(kind <= 1), 300, replace=False)
lead('simulated from ordinary characters', noisy(P[i]))
i = rng.choice(np.flatnonzero(kind == 2), 300, replace=False)
lead('simulated from cut halves', noisy(P[i]))
i = rng.choice(np.flatnonzero(li(ir)), 300, replace=False)
lc = lead('simulated from light rare Unicode (in neither set)', noisy(CR[i]))
i = rng.choice(len(CR), 300, replace=False)
lead('simulated from any rare Unicode (in neither set)', noisy(CR[i]))
ql = Q.astype('f4') @ L; ex = ql @ WX.T - hx; ep = ql @ WP.T - hp; o = np.argsort(-lr)[:20]; j = ex.argmax(1)
print('   real shapes with the largest lead: ' + ' | '.join(f'shape {a}: {lr[a]:+.1f} {NAME[cg[j[a]]][:12]} of {"training" if src[2748:][j[a]] < 2748 else "other"} character {src[2748:][j[a]]}' for a in o))
print(f'   share of real shapes above the 95% / 99% point of the light rare Unicode control ({np.quantile(lc, .95):+.1f} / {np.quantile(lc, .99):+.1f}): {np.mean(lr > np.quantile(lc, .95)):.3f} / {np.mean(lr > np.quantile(lc, .99)):.3f}; best changed picture comes from a training character: real {np.mean(src[2748:][j] < 2748):.2f} (share of the candidates {np.mean(src[2748:] < 2748):.2f})')
np.save(f'/tmp/siclink262/mrlead_{m}.npy', lr)
print(f'{time.time() - t0:.0f}s')
