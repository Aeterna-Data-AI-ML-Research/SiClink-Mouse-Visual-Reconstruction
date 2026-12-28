"""EXP268: share of rightly placed hidden rehearsal trials along the session, in fine parts, pooled over the four recordings, with the chains of the order marked.
Also the same for the real test trials by the decode's own certainty (expected share right).     usage: along.py mouse REHEARSAL_DECODE REAL_DECODE [parts=40]"""
import sys
import numpy as np
sys.path.insert(0, '../exp256_order_v2')
from nce import OUT
from passchain import G
from clues6 import CH
m, dec, real = sys.argv[1:4]; NB = int(sys.argv[4]) if len(sys.argv) > 4 else 40
Jh = np.load(OUT / 'joint_g3r.npz'); nm = [str(x) for x in Jh['names']]
t = np.full(5 * G, -1); a = 0; bounds = []
for p, ch in CH: t[p * G + ch] = a + np.arange(len(ch)); bounds.append((a, p, len(ch))); a += len(ch)
print('chains (start, pass, length):', bounds)
ok_all, k_all, rec = [], [], []
E = np.zeros((4, NB)); N = np.zeros((4, NB))
for j in range(1, 5):
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
    tru = Jh['post'][nm.index(f'{m}_{j}')][h, 3].argmax(1) * G + h
    z = np.load(OUT / f'gaps_{dec}_{m}_{j}.npz'); g = z['gap'].astype(int)[G:]; p = z['p'][G:]
    ok = (g[np.arange(len(g)), p.argmax(1)] % G) == h
    ok_all.append(ok); k_all.append(t[tru]); rec.append(np.full(len(h), j))
    z = np.load(OUT / f'gaps_{real}_{m}_{j}.npz'); g = z['gap'].astype(int)[:G]; p = z['p'][:G].astype('f8')         # real test trials: expected right = belief of the chosen character; place = chosen place
    C = np.zeros((G, G)); np.add.at(C, (np.arange(G)[:, None], g % G), p); b = (t[g[np.arange(G), p.argmax(1)]] * NB // (5 * G)).clip(0, NB - 1)
    np.add.at(E[j - 1], b, C.max(1)); np.add.at(N[j - 1], b, 1)
ok, k, rec = map(np.concatenate, (ok_all, k_all, rec)); b = k * NB // (5 * G)
print(f'{m} rehearsal {dec}: right by part of the session (pooled over 4 recordings; n per part about {len(ok) // NB}); * = more than 2.5 standard errors below the mean {100 * ok.mean():.0f}%')
for i in range(NB):
    q = b == i; n = q.sum(); r = ok[q].mean(); se = np.sqrt(ok.mean() * (1 - ok.mean()) / n); per = ' '.join(f'{100 * ok[q & (rec == j)].mean():3.0f}' for j in range(1, 5))
    print(f'  part {i:2d} places {i * 5 * G // NB:5d}-{(i + 1) * 5 * G // NB - 1:5d}: {100 * r:3.0f}% (n {n:3d}) by recording {per} | real test trials, expected right: ' + ' '.join(f'{100 * E[j, i] / max(N[j, i], 1):3.0f}' for j in range(4)) + (' *' if r < ok.mean() - 2.5 * se else ''))
