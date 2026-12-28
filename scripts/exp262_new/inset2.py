"""EXP262: the practice image that stands out most clearly for a real Task 4 shape, for the shapes where one does (largest lead over the second image, 20 repeats, temperature 1). A sheet to SEE what sorts they are.
A DIAGNOSIS on this computer, nothing is fed back.   usage: inset2.py mouse out.png"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
pool = np.load(T / 'pool.npz')
kind, img = pool['kind'], pool['images']
A = np.linalg.inv(H @ H.T + np.diag(noise**2 / 20))
PA = P @ A
e = Q @ PA.T - .5 * (PA * P).sum(1)
o = np.argsort(e, 1)
best, lead = o[:, -1], e[np.arange(300), o[:, -1]] - e[np.arange(300), o[:, -2]]
order = np.argsort(-lead)
names = ['known', 'font', 'two halves', 'strokes']
for a, b in ((0, 40), (40, 100), (100, 200), (200, 300)):
    s = order[a:b]
    print(f'shapes {a + 1} to {b} by lead (lead {lead[s].max():.1f} to {lead[s].min():.1f}): best image is ' + ', '.join(f'{n} {np.mean(kind[best[s]] == k):.0%}' for k, n in enumerate(names)), flush=True)
n, cols = 160, 20
sheet = np.zeros((n // cols * 68, cols * 68), 'uint8')
for q, i in enumerate(order[:n]):
    r, c = divmod(q, cols)
    x = img[best[i]].copy()
    x[:3, :3 + 6 * kind[best[i]]] = 255                                  # mark of the kind: short = known, longer = font, halves, strokes
    sheet[r * 68 + 2:r * 68 + 66, c * 68 + 2:c * 68 + 66] = x
Image.fromarray(sheet).resize((cols * 68 * 2, n // cols * 68 * 2), Image.NEAREST).save(sys.argv[2])
np.savez(f'/tmp/siclink262/inset2_{m}.npz', best=best, lead=lead, order=order)
