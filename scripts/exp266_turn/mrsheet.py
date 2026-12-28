"""EXP266: picture sheet for the real shapes with the largest lead of a changed character: believed average picture (belief r4, built WITHOUT the changed pictures), best changed picture, best practice picture.
A DIAGNOSIS on this computer.      usage: mrsheet.py mouse out.png [n=24]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 24
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
lin = np.load(f'/tmp/siclink262/up_e/lin_{m}.npz'); CX = (np.load(T / f'e_{m}_6_mr.npz')['pred'].astype('f4') @ lin['lin'] + lin['off'])[2748:]
zx = np.load(T / 'poolmr.npz'); IX = zx['images'][2748:]; IP = np.load(T / 'pool.npz')['images']
A = np.linalg.inv(H @ H.T + np.diag(noise**2 / 20)).astype('f4'); L = np.linalg.cholesky(A.astype('f8')).astype('f4')
ql, WP, WX = Q @ L, P @ L, CX @ L
ep, ex = ql @ WP.T - .5 * (WP**2).sum(1), ql @ WX.T - .5 * (WX**2).sum(1); lr = ex.max(1) - ep.max(1); o = np.argsort(-lr)[:n]
z = np.load(f'/tmp/siclink260/states_r4_{m}.npz'); B = np.stack([(z['images'][r] >= 128).mean(0) for r in z['idx'][o]])
S = np.zeros((3 * 66, n * 66), 'u1')
for a, s in enumerate(o):
    for r, pic in enumerate((B[a] * 255, IX[ex[s].argmax()], IP[ep[s].argmax()])):
        S[r * 66 + 1:r * 66 + 65, a * 66 + 1:a * 66 + 65] = pic
Image.fromarray(S).resize((n * 66 * 2, 3 * 66 * 2), Image.NEAREST).save(out); print('leads', np.round(lr[o], 1))
