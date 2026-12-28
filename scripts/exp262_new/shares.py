"""EXP262: shares of the sorts of pictures among the real shapes (EM, corrected error), every sort the same total weight. Controls: real characters with the SAME STROKE COUNTS as the real shapes (strokesof.py), the exact picture struck out;
shapes simulated from each made-up sort, the exact picture struck out.      A DIAGNOSIS on this computer, nothing is fed back.      usage: shares.py mouse"""
import sys
import numpy as np
from diag import load, lme, ev, em, D
m = sys.argv[1]; d = load(m); P, lab, fam, ink = d['P'], d['lab'], d['fam'], d['ink']; rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
lab = lab.copy(); lab[lab == 0] = 1                                   # training characters count as font characters
S = {f: np.flatnonzero((lab == i) & (ink < .22)) for i, f in enumerate(fam) if i > 0}; S = {k: np.sort(rng.choice(j, min(len(j), 15000), replace=False)) for k, j in S.items() if len(j) > 300}
W = {k: np.asarray(P[j]) for k, j in S.items()}
def run(name, q, src=None):
    l = []
    for k, w in W.items():
        e = ev(q, w)
        if src is not None: e[((src[:, None] - w[None, :, :8])**2).sum(-1) < .5] = -1e9
        l.append(lme(e))
    pi = em(np.array(l).T); print(f'   {name:34s} ' + ' | '.join(f'{k[:13]} {100 * x:2.0f}' for k, x in zip(W, pi)), flush=True)
noise = lambda n: rng.normal(size=(n, 300)).astype('f4')
print(m, 'pictures', {k: len(v) for k, v in S.items()}); run('REAL', d['q']); run('REAL, first half', d['q'][:150]); run('REAL, second half', d['q'][150:])
z = np.load(D / f'strokes_{m}.npz'); w = z['W']; n0 = int((d['lab'] <= 1).sum()); i0 = np.flatnonzero(d['lab'] <= 1); ir = np.flatnonzero(np.array([fam[x] == 'rare' for x in range(len(fam))])[d['lab']])
row = np.r_[i0, ir]; assert len(i0) == 29628, len(i0)
print('   rows of the rare characters in the set', len(ir), 'named', len(w) - len(i0))
a = np.flatnonzero(w[:len(i0)] > 0); p = w[a] / w[a].sum()
for t in range(3): i = i0[rng.choice(a, 300, p=p)]; x = np.asarray(P[np.sort(i)]); run('control: characters, same strokes', x + noise(300), x[:, :8])
for k in W: i = rng.choice(len(W[k]), 300, replace=False); run('sim. ' + k, W[k][i] + noise(300), W[k][i][:, :8])
