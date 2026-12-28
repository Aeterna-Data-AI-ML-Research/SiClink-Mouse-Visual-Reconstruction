"""EXP262: how often does each LAYOUT of Chinese characters (the twelve signs of Unicode: beside, above, frame, ...) occur among the real shapes? Frames were 20 times too frequent (boxes.py): were the layouts drawn equally often?
Candidates with a known layout: font characters and rare Unicode characters (names; layouts from the CJKVI table, CHISE data, GPL, used for this diagnosis only). Shares by EM: likelihood of a layout = mean over its light pictures (ink .11 to .21), corrected error, temperature 1.5.
Yardsticks: 300 simulated shapes, true picture struck out, layouts as frequent as among light characters / all equally frequent.
A DIAGNOSIS on this computer, nothing is fed back.      usage: layouts.py mouse"""
import sys
import numpy as np
from pathlib import Path
import importlib.util
sys.argv = [sys.argv[0], sys.argv[1]]
spec = importlib.util.spec_from_file_location('lists', Path(__file__).with_name('lists.py')); L_ = importlib.util.module_from_spec(spec); spec.loader.exec_module(L_)
P, q, ok, allc, ev, rng, m = L_.P, L_.q, L_.ok, L_.allc, L_.ev, L_.rng, L_.m
OPS = '⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻'; ids = {}
for l in open('/tmp/siclink262/dl_ids/ids.txt', encoding='utf8'):
    p = l.rstrip('\n').split('\t')
    if len(p) >= 3 and p[0].startswith('U+'): ids[int(p[0][2:], 16)] = p[2]
cl = np.array([-1 if int(c) not in ids else (OPS.index(ids[int(c)][0]) if ids[int(c)][0] in OPS else 12) for c in allc]); cl[~ok] = -1
K = 13; J = [np.flatnonzero(cl == k) for k in range(K)]; n = np.array([len(j) for j in J]); nm = list(OPS) + ['one']
def like(q, out=None):
    o = []
    for j in J:
        e = ev(q, P[j])
        if out is not None:
            for a in range(0, len(q), 100): e[a:a + 100][((P[out[a:a + 100]][:, None] - P[j][None])**2).sum(-1) < 12] = -1e9
        o.append(L_.lme(e))
    return np.array(o).T
def em(l):
    pi = np.full(K, 1 / K); l = np.exp(l - l.max(1, keepdims=True))
    for _ in range(400): r = pi * l; r /= r.sum(1, keepdims=True); pi = (r.sum(0) + .2) / (len(l) + .2 * K)
    return pi
def row(name, l):
    pi = em(l); b = np.array([em(l[rng.integers(0, len(l), len(l))]) for _ in range(12)]).std(0); print(f'   {name:36s} ' + ' '.join(f'{a} {100 * v:4.1f}+-{100 * s:3.1f}' for a, v, s in zip(nm, pi, b)), flush=True); return pi
print(m, 'light pictures per layout', dict(zip(nm, n.tolist()))); print(f'   {"share among light characters, %":36s} ' + ' '.join(f'{a} {100 * v:4.1f}     ' for a, v in zip(nm, n / n.sum())))
row('REAL', like(q))
for name, w in (('simulated as among characters', n / n.sum()), ('simulated, twelve layouts equal', np.r_[np.full(12, 1 / 12), 0])):
    k = rng.choice(K, 300, p=w); i = np.array([rng.choice(J[a]) for a in k]); row(name, like(P[i] + rng.normal(size=(300, 300)).astype('f4'), i)); print(f'   {"      truth":36s} ' + ' '.join(f'{a} {100 * (k == b).mean():4.1f}     ' for b, a in enumerate(nm)))
