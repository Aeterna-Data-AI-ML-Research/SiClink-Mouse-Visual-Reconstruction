"""EXP262: design2.py continued. A fair count of close partners (new shapes cut to 4 repeats against training characters with 4) and a sheet of our drawings ordered by group, to SEE what the groups share.
A DIAGNOSIS on this computer: nothing goes back into a model, weight or drawing.   usage: design3.py mouse final.npz out.png"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
T = Path('/tmp/siclink260')
m = sys.argv[1]
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz')
W = e['W'].astype('f4')
tr, te = f['tr'].astype('f4') @ W, f['te'].astype('f4') @ W
c = tr.mean((0, 1))
rng = np.random.default_rng(0)


def corr(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    G = (a @ b.T + b @ a.T) / 2
    p = np.clip(np.diag(G), np.median(np.diag(G)) * .3, None)
    R = G / np.sqrt(p[:, None] * p[None])
    np.fill_diagonal(R, -9)
    return R


def cut(x, k):
    i = np.argsort(rng.random(x.shape[:2]), 1)[:, :k]
    y = np.take_along_axis(x, i[:, :, None], 1) - c
    return y[:, :k // 2].mean(1), y[:, k // 2:].mean(1)


cnt = lambda R: [float(np.mean(R.max(1) > t)) for t in (.5, .7, .85)] + [float(np.mean((R > .7).sum(1) >= 3))]
a = np.array([cnt(corr(*cut(te, 4))) for _ in range(12)])
b = np.array([cnt(corr(*cut(tr[rng.choice(2748, 300, replace=False)][:, :4], 4))) for _ in range(24)])
print(f'{m}, 4 repeats each: share of shapes with a partner alike above .5 / .7 / .85, and with three or more partners above .7')
print('   new shapes         ', np.round(a.mean(0), 3).tolist())
print('   training characters', np.round(b.mean(0), 3).tolist(), 'spread over sets', np.round(b.std(0), 3).tolist())
# all training characters as partners of training characters would be unfair (2,748 instead of 300 candidates); shown for scale only
R = corr(te[:, :10].mean(1) - c, te[:, 10:].mean(1) - c)
print('   new shapes, all 20 repeats', np.round(cnt(R), 3).tolist(), '| partners above .7 per shape: median', int(np.median((R > .7).sum(1))), 'mean', round(float((R > .7).sum(1).mean()), 1), 'largest', int((R > .7).sum(1).max()))
z = np.load(sys.argv[2])
key = 'images' if 'images' in z.files else [k for k in z.files if z[k].ndim == 3][0]
img = z[key]
print('   drawings', img.shape, z.files)
D = 1 - np.clip(R, -1, 1)
np.fill_diagonal(D, 0)
Z = linkage(D[np.triu_indices(300, 1)], 'average')
order = leaves_list(Z)
lab = fcluster(Z, .3, 'distance')
sheet = np.zeros((15 * 68, 20 * 68), 'uint8')
for n, i in enumerate(order):
    r, q = divmod(n, 20)
    sheet[r * 68 + 2:r * 68 + 66, q * 68 + 2:q * 68 + 66] = img[i]
    if n and lab[i] != lab[order[n - 1]]:
        sheet[r * 68:r * 68 + 68, q * 68:q * 68 + 1] = 160           # a grey bar where a new group starts
Image.fromarray(sheet).resize((20 * 68 * 2, 15 * 68 * 2), Image.NEAREST).save(sys.argv[3])
np.save(f'/tmp/siclink262/design_order_{m}.npy', order)
print('   sheet written, shapes in the order of the grouping; a grey bar marks the start of a group (distance .3)')
