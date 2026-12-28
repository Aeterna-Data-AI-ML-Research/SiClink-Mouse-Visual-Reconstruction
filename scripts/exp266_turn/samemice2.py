"""EXP266: did the two mice see the SAME new shapes in Task 4? Second test, through the response model (samemice.py's straight map between the mice is too weak).
Per mouse, the belief of every shape over the 61,628 practice pictures; for a shape of mouse 1 and one of mouse 2 the Bayes factor 'same picture' = log sum_c p1(c) p2(c) N.
Calibration on the 343 check characters (5 repeats, never seen by the models): 100 rows of mouse 1 against 343 columns of mouse 2 that hold the partner ('same') or the 243 others ('different'),
with the true pictures among the candidates and with all 343 struck out (as for new shapes). Then the new shapes, 20 repeats and 5 of the 20.
A DIAGNOSIS on this computer.      usage: samemice2.py [temperature=1]"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
tau = float(sys.argv[1]) if len(sys.argv) > 1 else 1.; rng = np.random.default_rng(3)
D = {m: data(m, 6, '_famb', 300, .5, None, 'oofu') for m in ('mice1', 'mice2')}; held = D['mice1']['held']; assert (held == D['mice2']['held']).all()
N = len(D['mice1']['P'])


def belief(m, q, K, keep):
    d = D[m]; L = np.linalg.cholesky(np.linalg.inv(d['H'] @ d['H'].T + np.diag(d['noise']**2 / K)).astype('f8')).astype('f4'); W = d['P'][keep] @ L
    e = ((q @ L) @ W.T - .5 * (W**2).sum(1)) / tau; e -= e.max(1, keepdims=True); p = np.exp(e.astype('f8')); return p / p.sum(1, keepdims=True)


def show(name, p1, p2, truth=None):
    S = np.log(p1 @ p2.T * p1.shape[1] + 1e-300); so = np.sort(S, 1); r = S.argmax(1); c = S.argmax(0)
    t = '' if truth is None else f' | true partner first {np.mean(r == truth):.2f}, its factor: median {np.median(S[np.arange(len(S)), truth]):+.1f}'
    print(f'   {name:60s} best factor of a row: 10/50/90% ' + ' '.join(f'{x:+5.1f}' for x in np.quantile(so[:, -1], [.1, .5, .9])) + f' | lead over the second: median {np.median(so[:, -1] - so[:, -2]):.1f}, 90% {np.quantile(so[:, -1] - so[:, -2], .9):.1f} | rows with a factor > 5: {np.mean(so[:, -1] > 5):.2f}, > 10: {np.mean(so[:, -1] > 10):.2f} | name each other {np.mean(c[r] == np.arange(len(S))):.2f}{t}', flush=True)
    from scipy.optimize import linear_sum_assignment
    n = min(S.shape); i, j = linear_sum_assignment(-S[:n, :n]); print(f'      best one-to-one matching of the first {n} x {n}: mean factor {S[i, j].mean():+.2f}' + ('' if truth is None else f', true partners {np.mean(j == i):.2f}') + f' | best other shape in the row (partner left out where known): median {np.median(np.sort(np.where(np.eye(*S.shape, dtype=bool) & (truth is not None), -99, S), 1)[:, -1]):+.1f}', flush=True)
    return S


print(f'temperature {tau:g}')
for strike in (0, 1):
    keep = np.ones(N, bool)
    if strike: keep[held] = False
    Y = {m: D[m]['Y'][held] for m in D}; p1 = belief('mice1', Y['mice1'][:100], 5, keep); p2 = belief('mice2', Y['mice2'], 5, keep)
    print(f' check characters, 5 repeats, true pictures {"STRUCK OUT of" if strike else "among"} the candidates')
    show('SAME (partner among 343 columns)', p1, p2, np.arange(100)); show('DIFFERENT (243 other columns)', p1, p2[100:])
    pa = belief('mice1', Y['mice1'][:171], 5, keep); show('SAME, 171 x 171', pa, p2[:171], np.arange(171)); show('DIFFERENT, 171 x 171', pa, p2[171:342])
keep = np.ones(N, bool); Q = {m: D[m]['Q'] for m in D}
print(' new shapes'); b1, b2 = belief('mice1', Q['mice1'], 20, keep), belief('mice2', Q['mice2'], 20, keep); S = show('NEW SHAPES, 20 repeats, 300 x 300', b1, b2); show('NEW SHAPES, 20 repeats, first 171 x last 171', b1[:171], b2[129:])
np.save(f'/tmp/siclink262/samemice2_S.npy', S)
te = {}
for m in D:
    f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz'); W = e['W']; P0 = e['pred'].astype('f4') @ W; c = P0[:2748].mean(0)
    ev, V = np.linalg.eigh(np.cov((P0[::3] - c).T)); V = np.ascontiguousarray(V[:, ::-1][:, :300]); te[m] = (f['te'].astype('f4') @ W - c) @ V
for s in range(2):
    k1, k2 = rng.permutation(20)[:5], rng.permutation(20)[:5]
    b1, b2 = belief('mice1', te['mice1'][:, k1].mean(1), 5, keep), belief('mice2', te['mice2'][:, k2].mean(1), 5, keep); show(f'NEW SHAPES, 5 of the 20 repeats ({s}), 300 x 300', b1, b2); show(f'NEW SHAPES, 5 of the 20 repeats ({s}), 171 x 171 at random', b1[rng.permutation(300)[:171]], b2[rng.permutation(300)[:171]])
# control inside one mouse: the same shapes from two halves of the repeats (what 'same' looks like for new shapes), and against a shuffled other half
for m in D:
    a, b = belief(m, te[m][:, :10].mean(1), 10, keep), belief(m, te[m][:, 10:].mean(1), 10, keep); show(f'NEW SHAPES, {m} alone, repeats 1-10 against 11-20', a, b, np.arange(300))
