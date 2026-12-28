"""EXP262: fifteenth guess: are the new Task 4 shapes characters changed on the level of strokes: mixed, altered or with a part replaced (newkinds.py)? For every sort the summed evidence of equally many pictures
of the same ink range (.12 to .20), 20 repeats. Yardsticks, true picture struck out: simulated from each sort, and LIGHT ordinary characters (the control that decided against "strokes removed").
A DIAGNOSIS on this computer; nothing is fed back.      usage: nkdiag.py mouse [fix=1]      fix=1: model error corrected per direction by the check characters (errfix.py)"""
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
st, lin = np.load(T / f'e_{m}_6_nks.npz')['pred'].astype('f4'), np.load(D / f'up_e/lin_{m}.npz')
CX = (st @ lin['lin'] + lin['off'])
zx = np.load(T / 'poolnks.npz'); code, ix = zx['code'], (zx['images'] >= 128).mean((1, 2))
part = code.copy()
print(f'{m}: predictions of the 2,748 training pictures against those of the practice set: correlation {np.corrcoef(CX[:2748].ravel()[::7], P[:2748].ravel()[::7])[0, 1]:.4f}')
zr = np.load(R / 'runs/exp262/cloud20/plango.npz'); ir = (zr['images'] >= 128).mean((1, 2)); CR = g(R / f'runs/exp262/cloud20/hvP_{m}_0.npy')
zs = np.load(D / 'so/gw_kept.npz'); so, is_ = zs['name'], (zs['images'] >= 128).mean((1, 2)); CS = g(D / f'so/gwP_{m}.npy')
li = lambda i: (i > .12) & (i < .20)
zg = np.load(D / 'gwn/gw_kept.npz'); gn, ig = zg['name'], (zg['images'] >= 128).mean((1, 2)); CN = g(D / f'gwn/gwP_{m}.npy')
KIND = {'mixed': (1,), 'altered': (2,), 'replaced': (3,)}
S = {'ordinary': P[(kind <= 1) & li(ip)], 'rare Unicode': CR[li(ir)], 'cut halves': P[(kind == 2) & li(ip)], 'strokes out': CS[np.char.startswith(so, 'so') & ~np.char.startswith(so, 'so101') & li(is_)], 'designer pairs': CN[~np.char.startswith(gn, 'new-in') & li(ig)], 'designer frames': CN[np.char.startswith(gn, 'new-in') & li(ig)]}
for k, v in KIND.items():
    S[k] = CX[np.isin(part, v) & li(ix)]
names = list(S); n_ = 3000
print('   pictures of a sort:', {k: len(v) for k, v in S.items()}, '| used of each', n_)
C = np.concatenate([S[k][rng.permutation(len(S[k]))[:n_]] for k in names]); lab = np.concatenate([np.full(min(len(S[k]), n_), i) for i, k in enumerate(names)])
E_ = H @ H.T
if 'fix=1' in sys.argv:
    D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / d['K'])
    l_, q_ = np.linalg.eigh(C0); E_ = D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_
l_, q_ = np.linalg.eigh(E_); H = (q_ * np.sqrt(l_.clip(0))).astype('f4')
Sg = E_ + np.diag(noise**2 / K); A = np.linalg.inv(Sg).astype('f4'); L = np.linalg.cholesky(A.astype('f8')).astype('f4')
W = C @ L; h = .5 * (W**2).sum(1) - np.log(n_ / np.bincount(lab)[lab]).astype('f4')            # every sort gets the same total weight
sim = lambda i: C[i] + rng.normal(size=(len(i), M)).astype('f4') @ H.T + rng.normal(size=(len(i), M)).astype('f4') * noise / K**.5


def show(n, q, truth=None):
    e = (q.astype('f4') @ L) @ W.T - h
    if truth is not None:                                                     # the true picture and its near copies out
        for a, i in enumerate(truth): e[a, ((W - W[i])**2).sum(1) < 12] = -1e9
    a = e.max(1, keepdims=True)
    s = np.stack([np.log(np.exp(e[:, lab == k] - a).sum(1) + 1e-30) for k in range(len(names))], 1)
    p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    print(f'   {n:34s} ' + ' '.join(f'{v:4.0%}' for v in p.mean(0)) + f' | best evidence {(a[:, 0] - .5 * ((q @ L)**2).sum(1)).mean():.1f}', flush=True)


print('   belief by sort (rows: what is judged) ' + ' | '.join(names))
show('REAL SHAPES', Q)
i = rng.choice(len(C), 300, replace=False); show('true picture left in the set', sim(i))
for k, n in enumerate(names):
    i = rng.choice(np.flatnonzero(lab == k), 150, replace=False)
    show('simulated: ' + n, sim(i), i)
print(f'{time.time() - t0:.0f}s')
