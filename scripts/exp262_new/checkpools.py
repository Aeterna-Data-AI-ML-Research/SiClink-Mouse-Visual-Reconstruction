"""EXP262, review of Dec 27: are pictures and predictions of the added practice sets in the same order, and does the belief point at the pictures it names?
1 the 2,748 training pictures at the head of every set must have the same predictions everywhere;  2 a picture that is in two sets must have the same prediction in both (against shuffled pairs);  3 the likeliest picture of every shape,
fetched again from its set by its number, must be the one stored in states_*.npz, and its predicted response must fit the measured one far better than a random picture.      usage: checkpools.py mouse states_name [set:tag,...]"""
import sys, zipfile
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4')); from dec import T, data
m, st = sys.argv[1:3]; SETS = [s.split(':') for s in (sys.argv[3] if len(sys.argv) > 3 else 'poolrr:_rrG,poolbd:_bdG3,poolnk:_nkG3,poolpr:_prG3').split(',')]; N = 2748
d = data(m, 6, '_GXV', 300, .5, None, 'oofg'); pj = lambda p: p.astype('f4') if p.shape[1] == 300 else p.astype('f4') @ d['lin'] + d['off']
H, head, bad = {}, None, 0; n0 = [len(np.load(T / 'poolxv.npz')['kind']), len(np.load(T / 'bigpool.npz')['fam']) - N]; at = sum(n0); z = np.load(T / f'states_{st}_{m}.npz'); L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T).astype('f8') + np.diag(d['noise']**2 / 20))).astype('f4'); y = d['Q'] @ L
for f, e in SETS:
    I, P = np.load(T / f'{f}.npz')['images'], np.load(T / f'e_{m}_6{e}.npz')['pred']; assert len(I) == len(P), (f, len(I), len(P)); h = pj(P[:N]); head = h if head is None else head; a = np.abs(h - head).max(); print(f'{m} {f}: {len(I) - N} pictures; training pictures at the head: largest difference {a:.4f} (spread {head.std():.2f})')
    bad += a > .05 * head.std() + .02; K = [np.packbits(v).tobytes() + v[::7].tobytes()[:64] for v in (I[N:])] if False else [hash(v.tobytes()) for v in I[N:]]; two = [(H[k], i) for i, k in enumerate(K) if k in H]
    if two:
        a_ = np.stack([q[0] for q in two[:3000]]); b_ = pj(P[N + np.array([q[1] for q in two[:3000]])]); r = np.random.default_rng(0).permutation(len(a_)); print(f'     {len(two)} pictures also in an earlier set: root mean square difference {np.sqrt(((a_ - b_)**2).mean()):.4f}, shuffled {np.sqrt(((a_ - b_[r])**2).mean()):.3f}')
    pick = np.random.default_rng(1).permutation(len(K))[:40000]; Q = pj(P[N + pick]); H |= {K[i]: Q[j] for j, i in enumerate(pick) if K[i] not in H}
    n = len(I) - N; k = np.flatnonzero((z['best_at'] >= at) & (z['best_at'] < at + n))
    if len(k):
        g = N + z['best_at'][k] - at; same = (I[g] == z['images'][z['best'][k]]).all((1, 2)).mean(); X = pj(P[g]) @ L; rn = pj(P[N + np.random.default_rng(2).integers(0, n, len(k))]) @ L; s = lambda X: ((y[k] - X)**2).sum(1).mean() / 300
        print(f'     likeliest picture of {len(k)} shapes is from this set: stored picture the same {100 * same:.0f}%; misfit {s(X):.2f} (random picture {s(rn):.2f})'); bad += same < 1
    at += n; del I, P
share = np.searchsorted(np.cumsum([0] + n0 + [0]), z['best_at']); print('all numbers below the total', bool(z['best_at'].max() < at), '|', 'NO ERROR FOUND' if not bad else 'ERROR')
