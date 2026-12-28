"""EXP266: units that answer the NEW shapes with far more variety than training characters (outside.py found unit 111 of mouse 1). Per unit: signal variance between shapes (noise removed), new / training,
in spikes per trial; for the most extreme units the spread of the shape means (training against new) and a sheet with the believed pictures of the new shapes that drive the unit most and least.
A DIAGNOSIS on this computer.      usage: unit111.py mouse out.png"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T
m, out = sys.argv[1], sys.argv[2]
f = np.load(T / f'f_{m}_6.npz'); tr, te = f['tr'].astype('f4'), f['te'].astype('f4'); U = tr.shape[2] // 12
a, b = tr.reshape(len(tr), tr.shape[1], U, 12).sum(3), te.reshape(len(te), te.shape[1], U, 12).sum(3)                     # spikes per trial and unit (in the units of the stored features)
def sig(x):
    K = x.shape[1]; n = ((x - x.mean(1, keepdims=True))**2).sum((0, 1)) / (len(x) * (K - 1)); return x.mean(1).var(0) - n / K, n
(s1, n1), (s2, n2) = sig(a), sig(b); ratio = s2 / np.maximum(s1, 1e-9); o = np.argsort(-(s2 - s1) / n1)[:6]
print(f'{m}: {U} units | signal between shapes, new / training: median over units {np.median(ratio):.2f}, 10% {np.quantile(ratio, .1):.2f}, 90% {np.quantile(ratio, .9):.2f} | mean rate new / training: median {np.median(b.mean((0, 1)) / np.maximum(a.mean((0, 1)), 1e-9)):.3f}')
z = np.load(f'/tmp/siclink260/states_r4_{m}.npz'); bel = lambda s: (lambda v: v / max(v.max(), 1e-6) * 255)((z['images'][z['idx'][s]] >= 128).mean(0))
ink = (np.load(T / 'pool.npz')['images'][:2748] >= 128); S = np.zeros((len(o) * 66, 25 * 66), 'u1')
for r, u in enumerate(o):
    ma, mb = a[:, :, u].mean(1), b[:, :, u].mean(1); q = [.01, .1, .5, .9, .99]
    c_ink = np.corrcoef(ma, ink.mean((1, 2)))[0, 1]; rows = ink.any(2); cols = ink.any(1); c_bot = np.corrcoef(ma, ink[:, 44:56].mean((1, 2)))[0, 1]; c_top = np.corrcoef(ma, ink[:, 8:20].mean((1, 2)))[0, 1]
    print(f'   unit {u}: signal new / training {s2[u] / n1[u]:.2f} / {s1[u] / n1[u]:.2f} (trial noise 1) | shape means, training 1/10/50/90/99%: {np.round(np.quantile(ma, q), 2)} | new: {np.round(np.quantile(mb, q), 2)} | new shapes above the training 99%: {int((mb > np.quantile(ma, .99)).sum())}, below its 1%: {int((mb < np.quantile(ma, .01)).sum())} | training: correlation with ink {c_ink:+.2f}, ink in the top rows {c_top:+.2f}, bottom rows {c_bot:+.2f}')
    k = np.argsort(-mb)
    for c, s in enumerate(list(k[:14]) + list(k[-10:])): S[r * 66 + 1:r * 66 + 65, (c + (c >= 14)) * 66 + 1:(c + (c >= 14)) * 66 + 65] = bel(s)
    if r < 2:
        kt = np.argsort(-ma); np.save(f'/tmp/siclink262/unit_{m}_{u}_train_top.npy', kt[:24])
Image.fromarray(S).save(out)
# the training characters that drive the first unit most
u = o[0]; kt = np.argsort(-a[:, :, u].mean(1))[:24]; I = np.load(T / 'pool.npz')['images'][:2748]; S2 = np.zeros((66, 24 * 66), 'u1')
for c, s in enumerate(kt): S2[1:65, c * 66 + 1:c * 66 + 65] = I[s]
Image.fromarray(S2).save(out.replace('.png', '_train.png'))
