"""EXP262: what stands INSIDE the frames of the real shapes? For shapes that are certain about their frame (boxes.py) the evidence of a LIST of second parts = mean likelihood over the list, summed over the shapes (log). A short list that holds the true parts wins
clearly against the long one, even when no single part can be read. Pictures: structure.py (51 parts x the 220 characters with the fewest strokes, two weights).
Yardstick: simulated shapes with the second part drawn from each list.      A DIAGNOSIS on this computer, nothing is fed back.      usage: inside.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4')); sys.path.insert(0, str(R / 'scripts/exp262_new'))
from dec import T, data
from structure import PARTS, U
m = sys.argv[1]; D = Path('/tmp/siclink262'); N = 2748; rng = np.random.default_rng(0)
cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:220]
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); Q, noise = d['Q'].astype('f4'), d['noise']
D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / 5)
l_, q_ = np.linalg.eigh(C0); E = D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_ + np.diag(noise**2 / 20); L = np.linalg.cholesky(np.linalg.inv(E)).astype('f4'); Li = np.linalg.inv(L).astype('f4')
u = np.load(D / f'up_e/lin_{m}.npz'); X = (np.load(T / f'e_{m}_6_st.npz')['pred'][N:].astype('f4') @ u['lin'] + u['off']) @ L; code = np.load(T / 'poolst.npz')['code'][N:]
part, bold, sec = code // 1000, code % 1000 >= 500, code % 500
P = np.load(D / f'up_b/b_{m}.npz')['P'].astype('f4') @ L; lab = np.load(D / 'up_b/b_img.npz')['lab']; other = P[(lab != 10)]           # everything but the framed pictures
if len(other) == len(P): print('check the family number')
TT = 1.5
ev = lambda q, W: (q @ W.T - .5 * (W**2).sum(1)) / TT
lme = lambda a: (lambda x: x[..., 0] + np.log(np.exp(a - x).mean(-1)))(a.max(-1, keepdims=True))
ns = np.array([1] * 2 + [2] * 17 + [3] * 50 + [4] * 151)[:220]                                               # strokes, from the order of the table (roughly)
S22 = np.array([cs.index(c) for c in '不井千口土大女子山川工弓心斤日月木水火牛王石' if c in cs])
LIST = {'all 220': np.arange(220), '1-2 strokes': np.flatnonzero(ns <= 2), '3 strokes': np.flatnonzero(ns == 3), '4 strokes and more': np.flatnonzero(ns > 3), 'the 22 simple characters of Task 1': S22,
        '22 others of the same strokes': np.array([rng.choice(np.setdiff1d(np.flatnonzero(ns == ns[i]), S22)) for i in S22])}
print(m, 'lists:', {k: len(v) for k, v in LIST.items()}, '| 3 strokes:', ''.join(cs[i] for i in LIST['3 strokes'])[:60])
GRP = {'closed box': [0], 'open: 门 冂': [1, 2], '匚 凵 几': [3, 4, 12], '厂 广 尸 疒 虍': [5, 6, 7, 8, 13], '辶 廴': [9, 10], '勹': [11], 'line below': [14], 'line above': [15], 'left part': list(range(16, 32)), 'top part': list(range(32, 41)), 'bottom part': list(range(41, len(PARTS)))}
q = Q @ L; eo = lme(ev(q, other[rng.choice(len(other), 150000, replace=False)]))
GRP = {n: [k for k in g if (part == k).any()] for n, g in GRP.items()}
et = np.stack([np.max([lme(ev(q, X[part == k])) for k in g], 0) for g in GRP.values()], 1); g_ = et.argmax(1)


def lists(name, q, k):
    """k: the frame of each shape; evidence of every list relative to all 220, mean over shapes, best of the two weights"""
    o = []
    for n, s in LIST.items():
        v = np.stack([np.stack([lme(ev(q[a:a + 1], X[(part == k[a]) & (bold == b) & np.isin(sec, s)]))[0] for a in range(len(q))]) for b in (0, 1)]); o.append(v)
    o = np.array(o); o = o - o[0]
    print(f'   {name:42s} {len(q):3d} | ' + ' | '.join(f'{n[:20]} {o[i].mean(0).mean():+.2f} +- {o[i].mean(0).std() / len(q)**.5:.2f}' for i, n in enumerate(LIST) if i))


tot = []
for j, (n, g) in enumerate(GRP.items()):
    a = np.flatnonzero((g_ == j) & (et[:, j] > eo + 1.5)); k = [g[int(np.argmax([lme(ev(q[i:i + 1], X[part == p]))[0] for p in g]))] for i in a]
    if len(a) > 2: lists('real, ' + n, q[a], k)
    print(f'      {n}: {len(a)} shapes; parts ' + ''.join(PARTS[p][0] for p in k)); tot += list(zip(a.tolist(), k))
a, k = np.array([t[0] for t in tot]), [t[1] for t in tot]; lists('REAL, all frames together', q[a], k)
for n, s in LIST.items():
    i = np.array([rng.choice(np.flatnonzero((part == p) & np.isin(sec, s))) for p in k]); x = X[i] + rng.normal(size=(len(i), 300)).astype('f4'); lists('simulated from: ' + n, x, k)
