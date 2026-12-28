"""EXP266: the deeper joined pairs (recomb.py mouse 45 36: for the 36 shapes whose belief lies most on left-right characters, every left part x every right part of their 45 best such characters).
If these shapes ARE font-like left + right pairs of parts that exist in the hosts' font, the true pair is now among the candidates for most of them and leads by 10 nats or more.
Lead of the best joined pair over the best other candidate (practice, structure, bordered, rare sets and the first joined set), per shape, with a sheet.
A DIAGNOSIS on this computer.      usage: rcdiag2.py mouse out.png"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m, out = sys.argv[1], sys.argv[2]
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
lin = np.load(f'/tmp/siclink262/up_e/lin_{m}.npz'); cx = lambda t: (np.load(T / f'e_{m}_6_{t}.npz')['pred'].astype('f4') @ lin['lin'] + lin['off'])[2748:]
CR = np.load(R / f'runs/exp262/cloud20/hvP_{m}_0.npy'); PO = np.concatenate([P, cx('st'), cx('bd'), CR, cx('rc1')])
IO = np.concatenate([np.load(T / 'pool.npz')['images'], np.load(T / 'poolst.npz')['images'][2748:], np.load(T / 'poolbd.npz')['images'][2748:], np.load(R / 'runs/exp262/cloud20/plango.npz')['images'], np.load(T / f'poolrc_{m}.npz')['images'][2748:]])
zc = np.load(T / f'poolrc2_{m}.npz'); IC = zc['images'][2748:]; meta, inv = zc['meta'], zc['inv']; CC = cx('rc2'); shapes = np.unique(meta[:, 0])
L = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 20)).astype('f8')).astype('f4'); ql = Q[shapes] @ L
def ev(C):
    W = C @ L; return ql @ W.T - .5 * (W**2).sum(1)
eo, ec = ev(PO), ev(CC); own = np.zeros((len(shapes), len(IC)), bool); own[np.searchsorted(shapes, meta[:, 0]), inv] = True
lo = np.where(own, ec, -1e9).max(1) - eo.max(1); la = ec.max(1) - eo.max(1); so = np.sort(np.where(own, ec, -1e9), 1)
print(f'{m}: {len(shapes)} shapes, {len(IC)} joined pairs | lead of the best pair made for the shape: ' + ' '.join(f'{x:+.0f}' for x in np.sort(lo)[::-1]))
print(f'   shapes > 0: {int((lo > 0).sum())}, > 5: {int((lo > 5).sum())}, > 10: {int((lo > 10).sum())}, > 20: {int((lo > 20).sum())} | any pair of the set: > 5: {int((la > 5).sum())}, > 10: {int((la > 10).sum())} | best over second best pair: median {np.median(so[:, -1] - so[:, -2]):.1f}')
# yardstick: responses simulated from a joined pair of the shape's own list (true one among the candidates, 20 repeats)
rng = np.random.default_rng(1); Lh = np.linalg.cholesky(H @ H.T + np.diag(noise**2 / 20) + 1e-6 * np.eye(len(H))).astype('f4'); ys = []
for k in range(len(shapes)):
    c = rng.choice(np.flatnonzero(own[k])); q = (CC[c] + rng.standard_normal(H.shape[0]).astype('f4') @ Lh.T) @ L
    f = lambda C: (lambda W: q @ W.T - .5 * (W**2).sum(1))(C @ L); e2 = f(CC[own[k]]); ys.append(e2.max() - f(PO).max())
print(f'   yardstick, simulated from one pair of each shape\'s list: lead ' + ' '.join(f'{x:+.0f}' for x in np.sort(ys)[::-1]) + f' | > 5: {int((np.array(ys) > 5).sum())}, > 10: {int((np.array(ys) > 10).sum())}')
z = np.load(f'/tmp/siclink260/states_r4_{m}.npz'); bel = lambda s: (lambda b: b / max(b.max(), 1e-6) * 255)((z['images'][z['idx'][s]] >= 128).mean(0))
o = np.argsort(-lo); S = np.zeros((3 * 66, len(shapes) * 66), 'u1'); j = np.where(own, ec, -1e9).argmax(1)
for a, k in enumerate(o):
    for r, pic in enumerate((bel(shapes[k]), IC[j[k]], IO[eo[k].argmax()])): S[r * 66 + 1:r * 66 + 65, a * 66 + 1:a * 66 + 65] = pic
Image.fromarray(S).save(out)
