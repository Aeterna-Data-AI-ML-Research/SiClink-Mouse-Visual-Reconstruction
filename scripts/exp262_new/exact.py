"""EXP262: do SOME of the new Task 4 shapes have an exact match among all candidates (practice set, rare Unicode, GlyphWiki, new pairs, strokes out: about 450,000 pictures)? If the true picture is there, it usually stands well above the best
picture that is not a near-copy of it. Margin = evidence of the best picture minus that of the best clearly different one (predicted responses differ by more than 1 model error in total), 20 repeats, and the misfit of the best (1 = as a true picture).
Yardsticks: 300 simulated shapes of known / rare / GlyphWiki characters with the truth in the set and with the truth and its near-copies struck out.      A DIAGNOSIS on this computer.      usage: exact.py mouse [fix=1]      fix=1: model error corrected per direction by the check characters (errfix.py)"""
import sys
import time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m = time.time(), sys.argv[1]
rng = np.random.default_rng(5)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
M, K = P.shape[1], 20
kind = np.load(T / 'pool.npz')['kind']
D = Path('/tmp/siclink262')
g = lambda p: np.load(p).astype('f4')
z = {k: np.load(D / k / 'gw_kept.npz')['name'] for k in ('gw', 'gwn', 'so')}
code = np.load(R / 'runs/exp262/cloud20/plango.npz')['code']
C = np.concatenate([P, g(R / f'runs/exp262/cloud20/hvP_{m}_0.npy')] + [g(D / k / f'gwP_{m}.npy') for k in ('gw', 'gwn', 'so')])
lab = np.concatenate([np.where(kind <= 1, 0, np.where(kind == 2, 1, 2)), np.full(len(code), 3), np.full(len(z['gw']), 4), np.full(len(z['gwn']), 5), np.full(len(z['so']), 6)])
gn = ['known', 'halves', 'made-up', 'rare', 'GlyphWiki', 'new pair', 'strokes out']
who = np.concatenate([[f'p{i}' for i in range(len(P))], [chr(c) for c in code], z['gw'], z['gwn'], z['so']])
E_ = H @ H.T
if 'fix=1' in sys.argv:
    D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / d['K'])
    l_, q_ = np.linalg.eigh(C0); E_ = D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_
l_, q_ = np.linalg.eigh(E_); H = (q_ * np.sqrt(l_.clip(0))).astype('f4')
S = E_ + np.diag(noise**2 / K)
A = np.linalg.inv(S).astype('f4')
L = np.linalg.cholesky(A.astype('f8')).astype('f4')
C = C @ L                                                                   # whitened: distance 1 per direction = one typical error
n2 = .5 * (C**2).sum(1)
NEAR = 12.                                                                   # squared whitened distance below which two pictures count as the same (the typical true picture has 300)


def look(q, strike=None):
    q = q.astype('f4') @ L
    best, marg, mis = [], [], []
    for i in range(len(q)):
        e = C @ q[i] - n2
        if strike is not None:
            e[((C - C[strike[i]])**2).sum(1) < NEAR] = -1e9
        b = int(e.argmax())
        near = ((C - C[b])**2).sum(1) < NEAR
        best.append(b); marg.append(e[b] - e[~near].max()); mis.append(((q[i] - C[b])**2).sum() / M)
    return np.array(best), np.array(marg), np.array(mis)


Li = np.linalg.inv(L)
def sim(i):
    return C[i] @ Li + rng.normal(size=(len(i), M)).astype('f4') @ H.T + rng.normal(size=(len(i), M)).astype('f4') * noise / K**.5


def show(n, r, truth=None):
    b, a, q = r
    print(f'   {n:36s} margin median {np.median(a):5.2f}, above 4 / 8 / 12 / 16: ' + ' / '.join(f'{np.mean(a > t):.0%}' for t in (4, 8, 12, 16)) + f' | misfit {q.mean():.2f}' + (f' | right: all {np.mean(b == truth):.0%}, margin above 8: {np.mean((b == truth)[a > 8]):.0%}' if truth is not None else ''), flush=True)


print(f'{m}: {len(C)} candidates | {time.time() - t0:.0f}s', flush=True)
r = look(Q)
show('REAL SHAPES', r)
for s in (0, 3):
    i = rng.choice(np.flatnonzero(lab == s), 60, replace=False)
    x = sim(i)
    show(f'{gn[s]}, truth in the set', look(x), i)
    show(f'{gn[s]}, truth and near-copies struck out', look(x, i))
o = np.argsort(-r[1])[:22]
print('   real shapes with the largest margin: ' + ' '.join(f'#{j}:{who[r[0][j]]}({gn[lab[r[0][j]]][:5]},{r[1][j]:.0f},{r[2][j]:.2f})' for j in o))
for t in (4, 8):
    k = r[1] > t
    print(f'   sorts of the best picture where the margin is above {t}: ' + ', '.join(f'{gn[s]} {int((lab[r[0][k]] == s).sum())}' for s in range(7)))
np.savez(D / f'exact{"fix" if "fix=1" in sys.argv else ""}_{m}.npz', best=r[0], margin=r[1], misfit=r[2], lab=lab[r[0]], who=who[r[0]])
print(f'   {time.time() - t0:.0f}s')
