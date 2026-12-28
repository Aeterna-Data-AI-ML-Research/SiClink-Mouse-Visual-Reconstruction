"""EXP266: what are the few directions that hold half of the signal of the new shapes (rank.py)? For the first 10 principal directions of the new shapes' mean responses (model's 300 directions, noise units):
sheet with, per direction, the pixel map of the practice pictures that the response model sends there (correlation of every pixel with the predicted response along it, over 30,000 practice pictures:
white = ink there raises it, black = lowers it), then the believed pictures of the 7 shapes highest and the 7 lowest on it. Printed: share of the signal per direction and how the shapes spread on it
(a direction with two clumps is a yes/no property of the design). A DIAGNOSIS on this computer.      usage: factors.py mouse out.png"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m, out = sys.argv[1], sys.argv[2]; rng = np.random.default_rng(6)
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, Q, noise = d['P'], d['Q'], d['noise']
x = (Q - Q.mean(0)) / noise; u, s, vt = np.linalg.svd(x, full_matrices=False); sc = u * s
pool = np.load(T / 'pool.npz'); i = rng.choice(len(P), 30000, replace=False); I = (pool['images'][i] >= 128).reshape(len(i), -1).astype('f4'); I -= I.mean(0); In = np.sqrt((I**2).sum(0)) + 1e-6
z = np.load(f'/tmp/siclink260/states_r4_{m}.npz'); B = np.stack([(z['images'][r] >= 128).mean(0) for r in z['idx']])
n = 10; S = np.zeros((n * 66, 16 * 66), 'u1')
for j in range(n):
    p = ((P[i] - Q.mean(0)) / noise) @ vt[j]; p = p - p.mean(); mp = (I.T @ p) / (In * np.sqrt((p**2).sum())); mp = mp.reshape(64, 64)
    S[j * 66 + 1:j * 66 + 65, 1:65] = np.clip(128 + mp / np.abs(mp).max() * 127, 0, 255)
    o = np.argsort(sc[:, j]); v = sc[:, j]; g = np.sort(v); gap = np.diff(g); k = int(np.argmax(gap[20:-20])) + 20
    print(f'{m} direction {j + 1}: share of the variance {s[j]**2 / (s**2).sum():.3f} | spread: 5/25/50/75/95% {np.round(np.quantile(v, [.05, .25, .5, .75, .95]), 1)} | largest gap {gap[k]:.2f} after {k + 1} shapes (typical step {np.median(gap):.3f}) | kurtosis {((v / v.std())**4).mean():.1f}')
    for a, t in enumerate(list(o[-7:][::-1]) + list(o[:7])):
        S[j * 66 + 1:j * 66 + 65, (a + 1 + (a >= 7)) * 66 + 1:(a + 1 + (a >= 7)) * 66 + 65] = B[t] / max(B[t].max(), 1e-6) * 255
Image.fromarray(S).save(out)
