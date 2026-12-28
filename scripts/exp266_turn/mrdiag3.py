"""EXP266: are the new Task 4 shapes the hosts' 340 Task 1 characters, as they are or mirrored, flipped, turned, halves swapped (mirror3.py)? Exact match, 20 repeats: lead of the best such picture over the best picture
of the practice set (61,628 pictures; the Task 1 characters are not in it). Yardsticks: shapes simulated from each change (truth among the candidates), from light rare Unicode characters (truth in neither set).
A DIAGNOSIS on this computer (Task 4 test recordings); nothing is fed back.      usage: mrdiag3.py mouse [tag=mr3]"""
import sys, time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m = time.time(), sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else 'mr3'
rng = np.random.default_rng(8)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
M, K, D = P.shape[1], 20, Path('/tmp/siclink262')
lin = np.load(D / f'up_e/lin_{m}.npz'); CX = (np.load(T / f'e_{m}_6_{tag}.npz')['pred'].astype('f4') @ lin['lin'] + lin['off'])
print(f'{m}: predictions of the 2,748 training pictures against those of the practice set: correlation {np.corrcoef(CX[:2748].ravel()[::7], P[:2748].ravel()[::7])[0, 1]:.4f}')
code = np.load(T / f'pool{tag}.npz')['code'][2748:]; CX = CX[2748:]; cg, src = code // 100000, code % 100000
zr = np.load(R / 'runs/exp262/cloud20/plango.npz'); ir = (zr['images'] >= 128).mean((1, 2)); CR = np.load(R / f'runs/exp262/cloud20/hvP_{m}_0.npy').astype('f4')
NAME = {0: 'unchanged', 1: 'mirrored', 2: 'upside down', 3: 'quarter left', 4: 'half turn', 5: 'quarter right', 6: 'transposed', 7: 'transp. other', 8: 'swap left-right', 9: 'swap top-bottom'}
NAME = {k: v for k, v in NAME.items() if (cg == k).any()}
A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K)).astype('f4'); L = np.linalg.cholesky(A.astype('f8')).astype('f4')
noisy = lambda c: c + rng.normal(size=c.shape).astype('f4') @ H.T + rng.normal(size=c.shape).astype('f4') * noise / K**.5
WP, WX = P @ L, CX @ L; hp, hx = .5 * (WP**2).sum(1), .5 * (WX**2).sum(1)


def lead(n, q, show=True):
    ql = q.astype('f4') @ L
    ep, ex = ql @ WP.T - hp, ql @ WX.T - hx
    l = ex.max(1) - ep.max(1); j = ex.argmax(1); b = cg[j]
    if show:
        print(f'   {n:34s} lead: mean {l.mean():+6.1f}, median {np.median(l):+6.1f}, share > 0: {np.mean(l > 0):.2f}, > 5: {np.mean(l > 5):.2f}, > 10: {np.mean(l > 10):.2f} | best is: ' + ' '.join(f'{NAME[k][:9]} {np.mean(b == k):.2f}' for k in NAME), flush=True)
    return l, j


print(f'exact match (candidates: {len(CX)} pictures, {int((cg == cg[0]).sum())} of each change)')
lr, j = lead('REAL SHAPES', Q)
for k, n in NAME.items():
    i = rng.choice(np.flatnonzero(cg == k), 150, replace=False)
    lead('simulated from: ' + n, noisy(CX[i]))
lc, _ = lead('simulated: light rare Unicode', noisy(CR[rng.choice(np.flatnonzero((ir > .12) & (ir < .20)), 300, replace=False)]))
o = np.argsort(-lr)[:24]
print('   real shapes with the largest lead: ' + ' | '.join(f'{a}: {lr[a]:+.1f} {NAME[cg[j[a]]][:10]} #{src[j[a]]}' for a in o))
top = j[lr > 0]; u = np.unique(src[top]); print(f'   shapes with a lead > 0: {len(top)}, distinct source characters among them {len(u)}; share above the 95% / 99% point of the control ({np.quantile(lc, .95):+.1f} / {np.quantile(lc, .99):+.1f}): {np.mean(lr > np.quantile(lc, .95)):.3f} / {np.mean(lr > np.quantile(lc, .99)):.3f}')
np.savez(f'/tmp/siclink262/mrlead3_{tag}_{m}.npz', lead=lr, best=j, code=code)
print(f'{time.time() - t0:.0f}s')
