"""EXP262: are the new Task 4 shapes near copies of TRAINING characters (a training character with a few strokes changed)? No model: measured responses only, session 6.
Distance between two mean responses in units of the trial noise: sum over whitened directions of (a - b)^2 / (noise^2 (1/na + 1/nb)), divided by the number of directions: 1 = the same picture, larger = different.
For each shape: the nearest of the 2,748 training characters (their means of R repeats), the shape itself from R of its repeats. Control with the same numbers of repeats: training characters against the OTHER
training characters (how near is the nearest neighbour of an ordinary character), and against their own other repeats (what "the same picture" gives).
A DIAGNOSIS on this computer; nothing is fitted.      usage: near.py mouse"""
import sys
import numpy as np
from pathlib import Path
R0 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R0 / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]
rng = np.random.default_rng(6)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
f = np.load(T / f'f_{m}_6.npz')
tr, te = f['tr'].astype('f4'), f['te'].astype('f4')
N, K, U = tr.shape
Z = (tr.reshape(-1, U) @ d['lin']).reshape(N, K, -1) + d['off']
Q = (te.reshape(-1, U) @ d['lin']).reshape(300, 20, -1) + d['off']
s = Z.std(1, ddof=1).mean(0) if K > 1 else d['noise']                     # trial noise per direction, from the training repeats
ok = s > 1e-6 * s.max()
Z, Q, s = Z[:, :, ok], Q[:, :, ok], s[ok]
M = Z.shape[2]
print(f'{m}: training {N} characters x {K} repeats, {M} directions; new shapes 300 x 20', flush=True)
R = K // 2
ha, hb = Z[:, :R].mean(1) / s, Z[:, R:2 * R].mean(1) / s                  # two halves of the training repeats


def dist(a, b, na, nb):
    return ((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T) / (M * (1 / na + 1 / nb))


img = np.load(T / 'pool.npz')['images'][:N]
own = np.diag(dist(ha, hb, R, R))
c = rng.choice(N, 300, replace=False)
D = dist(ha[c], hb, R, R)
D[np.arange(300), c] = 1e9
nn_tr = D.min(1)
q = np.stack([Q[i, rng.choice(20, R, replace=False)].mean(0) for i in range(300)]) / s
Dq = dist(q, hb, R, R)
nn_te = Dq.min(1)
qa = np.stack([Q[i, :10].mean(0) for i in range(300)]) / s
qb = np.stack([Q[i, 10:].mean(0) for i in range(300)]) / s
own_te = np.diag(dist(qa, qb, 10, 10))
Dt = dist(qa, qb, 10, 10); Dt[np.arange(300), np.arange(300)] = 1e9
pc = lambda x: ' / '.join(f'{v:.2f}' for v in np.percentile(x, [5, 25, 50, 75, 95]))
print(f'   the same training character, {R} against {R} repeats:                       {pc(own)}   (5 / 25 / 50 / 75 / 95%)')
print(f'   a training character against its nearest OTHER training character:        {pc(nn_tr)}')
print(f'   a new shape ({R} repeats) against its nearest training character:          {pc(nn_te)}')
print(f'   the same new shape, 10 against 10 repeats:                                {pc(own_te)}')
print(f'   a new shape against its nearest OTHER new shape, 10 against 10:           {pc(Dt.min(1))}')
A = dist(ha[c], hb[c], R, R); A[np.arange(300), np.arange(300)] = 1e9
print(f'   a training character against the nearest of 299 other training ones:      {pc(A.min(1))}')
for t in (1.3, 1.5, 2.0):
    print(f'   nearest training character nearer than {t}: new shapes {np.mean(nn_te < t):.1%}, training characters {np.mean(nn_tr < t):.1%} | nearest other of the same 300: new {np.mean(Dt.min(1) < t):.1%}, training {np.mean(A.min(1) < t):.1%}')
# with all repeats: mean distance to ALL training characters (how ordinary is the response) and to the nearest
qq, yy = Q.mean(1) / s, Z.mean(1) / s
Df = dist(qq, yy, 20, K)
Dy = dist(yy[c], yy, K, K); Dy[np.arange(300), c] = 1e9
print(f'   all repeats: nearest training character, new shapes {pc(Df.min(1))} | training characters (own left out) {pc(Dy.min(1))}')
np.savez(f'/tmp/siclink262/near_{m}.npz', nn=Df.argmin(1), d=Df.min(1), nn_te=nn_te, nn_tr=nn_tr)
