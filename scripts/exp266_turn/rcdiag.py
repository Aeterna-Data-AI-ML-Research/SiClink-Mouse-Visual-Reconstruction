"""EXP266: do the pairs joined from a shape's own best candidates (recomb.py) explain the new shapes exactly? Lead of the best joined picture over the best of ALL other candidates on this computer
(practice set, structure set, rare Unicode, bordered characters), by way of joining; sheet of the largest leads (believed picture / best joined pair / best other picture).
A DIAGNOSIS on this computer.      usage: rcdiag.py mouse tag out.png [n=24]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m, tag, out = sys.argv[1], sys.argv[2], sys.argv[3]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 24
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
lin = np.load(f'/tmp/siclink262/up_e/lin_{m}.npz'); cx = lambda t: (np.load(T / f'e_{m}_6_{t}.npz')['pred'].astype('f4') @ lin['lin'] + lin['off'])[2748:]
CR = np.load(R / f'runs/exp262/cloud20/hvP_{m}_0.npy'); PO = np.concatenate([P, cx('st'), cx('bd'), CR])
IO = np.concatenate([np.load(T / 'pool.npz')['images'], np.load(T / 'poolst.npz')['images'][2748:], np.load(T / 'poolbd.npz')['images'][2748:], np.load(R / 'runs/exp262/cloud20/plango.npz')['images']])
zc = np.load(T / f'poolrc_{m}.npz'); IC = zc['images'][2748:]; meta, inv = zc['meta'], zc['inv']; CC = cx(tag); assert len(CC) == len(IC)
L = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 20)).astype('f8')).astype('f4'); ql = Q @ L
def ev(C):
    W = C @ L; return ql @ W.T - .5 * (W**2).sum(1)
eo, ec = ev(PO), ev(CC); bo = eo.max(1)
way = np.zeros(len(IC), int); way[inv] = meta[:, 1]                       # way of joining of each different picture (last writer wins; same picture, same way)
own = np.zeros((300, len(IC)), bool); own[meta[:, 0], inv] = True
for name, mask in (('any joined pair', np.ones_like(own)), ('pairs made for the shape itself', own), ('left + right', np.broadcast_to(way == 0, own.shape)), ('top + bottom', np.broadcast_to(way == 1, own.shape)), ('pairs made for OTHER shapes only', ~own)):
    ld = np.where(mask, ec, -1e9).max(1) - bo
    print(f'{m} {name:34s}: lead over the best other candidate: mean {ld.mean():+.1f}, median {np.median(ld):+.1f} | shapes > 0: {int((ld > 0).sum())}, > 5: {int((ld > 5).sum())}, > 10: {int((ld > 10).sum())}, > 20: {int((ld > 20).sum())}')
lead = ec.max(1) - bo; j = ec.argmax(1); o = np.argsort(-lead)[:n]; so = np.sort(ec, 1)
print('   largest leads:', ' '.join(f'{s}:{lead[s]:+.0f}' for s in o)); print(f'   lead of the best joined pair over the SECOND best joined pair: median {np.median(so[:, -1] - so[:, -2]):.1f}, 90% {np.quantile(so[:, -1] - so[:, -2], .9):.1f}')
z = np.load(f'/tmp/siclink260/states_r4_{m}.npz'); bel = lambda s: (lambda b: b / max(b.max(), 1e-6) * 255)((z['images'][z['idx'][s]] >= 128).mean(0))
S = np.zeros((3 * 66, n * 66), 'u1')
for a, s in enumerate(o):
    for r, pic in enumerate((bel(s), IC[j[s]], IO[eo[s].argmax()])): S[r * 66 + 1:r * 66 + 65, a * 66 + 1:a * 66 + 65] = pic
Image.fromarray(S).save(out); np.savez(f'/tmp/siclink262/rclead_{m}.npz', lead=lead, best=j)
