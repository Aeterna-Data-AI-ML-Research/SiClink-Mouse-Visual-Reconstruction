"""EXP262: a sheet of the near-twin groups among the new Task 4 shapes: per member the average believed picture (belief over the practice set, temperature 2) and the best practice picture.
Groups: shapes linked when their responses are at least `thr` as alike as a repeat of the same shape (twins.py). A DIAGNOSIS by eye on this computer; nothing is fed back.   usage: groups.py mouse out.png [thr]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R0 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R0 / 'scripts/exp260_task4'))
from dec import T, data
m, out = sys.argv[1], sys.argv[2]
thr = float(sys.argv[3]) if len(sys.argv) > 3 else .9
z = np.load(f'/tmp/siclink262/twins_{m}.npz')
rho, rel = z['rho'].copy(), z['rel']
r = rho
np.fill_diagonal(r, 0)
lab = np.arange(300)
for i, j in zip(*np.nonzero(r > thr)):
    a, b = lab[i], lab[j]
    if a != b:
        lab[lab == max(a, b)] = min(a, b)
u, c = np.unique(lab, return_counts=True)
gs = [np.flatnonzero(lab == g) for g in u[np.argsort(-c)] if (lab == g).sum() >= 2]
print(f'{m}: threshold {thr}: groups of sizes {[len(g) for g in gs][:30]} ({sum(len(g) for g in gs)} shapes)', flush=True)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Q, H, noise = d['P'], d['Q'], d['H'], d['noise']
A = np.linalg.inv(H @ H.T + np.diag(noise**2 / 20))
PA = P @ A
e = Q @ PA.T - .5 * (PA * P).sum(1)
img = np.load(T / 'pool.npz')['images']
rows = [g[:14] for g in gs[:14]]
W = 14
sheet = np.zeros((len(rows) * 2 * 66 + 4, W * 66 + 4), 'u1')
for a, g in enumerate(rows):
    for b, i in enumerate(g):
        w = np.exp((e[i] - e[i].max()) / 2)
        top = np.argsort(-w)[:400]
        mean = (w[top, None, None] * img[top].astype('f4')).sum(0) / w[top].sum()
        sheet[a * 132 + 2:a * 132 + 66, b * 66 + 2:b * 66 + 66] = mean.clip(0, 255).astype('u1')
        sheet[a * 132 + 68:a * 132 + 132, b * 66 + 2:b * 66 + 66] = img[e[i].argmax()]
    sheet[a * 132 + 133] = 90
Image.fromarray(sheet).resize((sheet.shape[1] * 2, sheet.shape[0] * 2), Image.NEAREST).save(out)
