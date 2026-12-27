"""EXP262: layouts of the real shapes. The final drawings (sheet.py) show many closed boxes around something simple. Layout of every picture of the broad set from its ink alone: closed box, open below (门 冂), line below, line above, other.
1. belief of the real shapes by layout (corrected error, temperature 2), against the share of each layout among ordinary light characters; 2. the shapes that are boxes for certain: which family draws them best (misfit 1 = as the true picture), and what is inside.
A DIAGNOSIS on this computer, nothing is fed back.      usage: boxes.py mouse"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; D = Path('/tmp/siclink262'); N = 2748
z = np.load(D / 'up_b/b_img.npz'); img = np.unpackbits(z['bits'], axis=1).reshape(-1, 64, 64).astype(bool); lab, fam = z['lab'].astype(int), [str(x) for x in z['fam']]
P = np.load(D / f'up_b/b_{m}.npz')['P'].astype('f4')
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); Q, noise = d['Q'].astype('f4'), d['noise']
D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / 5)
l_, q_ = np.linalg.eigh(C0); L = np.linalg.cholesky(np.linalg.inv(D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_ + np.diag(noise**2 / 20))).astype('f4')
# layout from the ink: share of each side of the ink's bounding box that is covered within 5 pixels
ys, xs = img.any(2), img.any(1); y0, y1, x0, x1 = ys.argmax(1), 63 - ys[:, ::-1].argmax(1), xs.argmax(1), 63 - xs[:, ::-1].argmax(1)
side = np.zeros((len(img), 4), 'f4')
for a in range(0, len(img), 20000):
    b = img[a:a + 20000]; i = np.arange(len(b)); r = np.arange(64)
    for k, (st, ax, sg) in enumerate(((y0, 0, 1), (y1, 0, -1), (x0, 1, 1), (x1, 1, -1))):
        c = np.zeros((len(b), 64), bool)
        for t in range(6):
            p = (st[a:a + len(b)] + sg * t).clip(0, 63); c |= b[i, p] if ax == 0 else b[i, :, p]
        lo, hi = (x0, x1) if ax == 0 else (y0, y1); lo, hi = lo[a:a + len(b)], hi[a:a + len(b)]
        ins = (r >= lo[:, None]) & (r <= hi[:, None]); side[a:a + len(b), k] = (c & ins).sum(1) / ins.sum(1).clip(1)
top, bot, lef, rig = side.T; h, w = y1 - y0 + 1, x1 - x0 + 1; full = (h > 34) & (w > 34)
lay = np.zeros(len(img), int); names = ['other', 'closed box', 'open below', 'line below', 'line above']
lay[(bot > .93) & full] = 3; lay[(top > .93) & full] = 4; lay[(top > .9) & (lef > .9) & (rig > .9) & full] = 2; lay[(side.min(1) > .9) & full] = 1
ink = img.reshape(len(img), -1).mean(1); light = (lab <= 1) & (ink > .12) & (ink < .20); light[:N] |= (ink[:N] > .12) & (ink[:N] < .20)
W = P @ L; q = Q @ L; lp = (q @ W.T - .5 * (W**2).sum(1)) / 2; mis = lambda i, j: ((q[i] - W[j])**2).sum(-1) / 300
n = np.bincount(lay, minlength=5); pr = lp - np.log(n)[lay]                                    # every layout the same total weight
pr = np.exp(pr - pr.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True); by = np.stack([pr[:, lay == k].sum(1) for k in range(5)], 1)
print(f'{m}: pictures per layout', dict(zip(names, n.tolist())), '\n   shapes with more than 80% belief in a layout (every layout starts with the same weight):', {names[k]: int((by[:, k] > .8).sum()) for k in range(5)},
      '\n   share among light ordinary characters of the font (in 300):', {names[k]: round(300 * float((lay[light] == k).mean()), 1) for k in range(5)})
code = np.load(T / 'poolst.npz')['code'][N:]; f2 = lab.astype(int).copy(); fr = np.flatnonzero(lab == fam.index('framed')); fam2 = fam + ['framed bold']
if len(fr) == len(code): f2[fr[code % 1000 >= 500]] = len(fam)
A = np.flatnonzero(by[:, 1] > .8); box = np.flatnonzero(lay == 1); rows = []
print('   boxes for certain:', A.tolist())
for k in range(len(fam2)):
    j = box[f2[box] == k]
    if len(j) < 5: continue
    t = ((q[A][:, None] - W[j][None])**2).sum(-1) / 300; b = t.argmin(1); rows.append((k, j[b], t.min(1)))
    print(f'      {fam2[k]:14s} {len(j):5d} boxes | misfit of the best one: median {np.median(t.min(1)):.2f}, below 1.15 in {np.mean(t.min(1) < 1.15):.0%} | ' + ' '.join(f'{v:.2f}' for v in t.min(1)))
S = [np.concatenate([img[i] * 255 for i in b], 1) for _, b, _ in rows]
best = np.array([t for _, _, t in rows]).argmin(0); print('      best family per shape:', {fam2[rows[k][0]]: int((best == k).sum()) for k in range(len(rows))})
Image.fromarray(np.concatenate(S).astype('u1')).save(f'/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/boxes_{m}.png')
np.savez(D / f'layout_{m}.npz', by=by, lay=lay)
