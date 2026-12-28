"""EXP266: which pictures fit the real Task 4 responses best, shape by shape? Sheet of the shapes whose best candidate fits about as well as a true picture would (misfit near 1 or below), sorted by misfit:
row 1 believed average picture (belief r4), rows 2-4 the three best single pictures of the practice set (61,628) + rare Unicode (72,574) + changed characters, with their misfit printed.
A DIAGNOSIS on this computer.      usage: bestfit.py mouse out.png [n=20] [skip=0]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 20; skip = int(sys.argv[4]) if len(sys.argv) > 4 else 0
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']; M = P.shape[1]
zr = np.load(R / 'runs/exp262/cloud20/plango.npz'); CR = np.load(R / f'runs/exp262/cloud20/hvP_{m}_0.npy').astype('f4')
C = np.concatenate([P, CR]); IM = [np.load(T / 'pool.npz')['images'], zr['images']]
pic = lambda i: IM[0][i] if i < len(P) else IM[1][i - len(P)]
A = np.linalg.inv(H @ H.T + np.diag(noise**2 / 20)).astype('f4'); L = np.linalg.cholesky(A.astype('f8')).astype('f4')
ql, W = Q @ L, C @ L
e = ql @ W.T - .5 * (W**2).sum(1); top = np.argsort(-e, 1)[:, :3]; mis = -2 * (np.take_along_axis(e, top, 1) - .5 * (ql**2).sum(1)[:, None]) / M
o = np.argsort(mis[:, 0])[skip:skip + n]
print(m, 'misfit of the best picture: quantiles 5/25/50/75/95%', np.round(np.quantile(mis[:, 0], [.05, .25, .5, .75, .95]), 2), '| signal size of the real responses against training characters:', round(float((ql**2).sum(1).mean() / ((d['Y'] @ L)**2).sum(1).mean()), 2))
print('shapes:', list(o)); print('misfit best:', np.round(mis[o, 0], 2)); print('gap to 2nd, 3rd (nats):', np.round((mis[o, 1] - mis[o, 0]) * M / 2, 1), np.round((mis[o, 2] - mis[o, 0]) * M / 2, 1))
z = np.load(f'/tmp/siclink260/states_r4_{m}.npz'); B = np.stack([(z['images'][r] >= 128).mean(0) for r in z['idx'][o]])
S = np.zeros((4 * 66, n * 66), 'u1')
for a, s in enumerate(o):
    for r, p in enumerate([B[a] * 255] + [pic(i) for i in top[s]]):
        S[r * 66 + 1:r * 66 + 65, a * 66 + 1:a * 66 + 65] = p
Image.fromarray(S).resize((n * 66 * 2, 4 * 66 * 2), Image.NEAREST).save(out)
