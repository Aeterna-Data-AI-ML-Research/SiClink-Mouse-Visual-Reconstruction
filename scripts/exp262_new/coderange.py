"""EXP262: are the new Task 4 shapes characters from one stretch of the Unicode table (which is ordered by radical)? A DIAGNOSIS on this computer: nothing goes back into a model, weight or drawing.
For every real shape the font character of the practice set that explains its response best, and that character's code point. Compared with the code points of all font characters of the set (chance).
usage: coderange.py mouse"""
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, '/tmp/siclink262/scripts/exp260_task4')
from dec import T, data
m = sys.argv[1]
U = Path('/Volumes/pics/kaggle/SiClink/Untitled/runs/exp227_cleanroom_t1')
code = {}
for f in sorted(U.glob('rest*.npz')):
    z = np.load(f)
    for c, im in zip(z['chars'], z['images']):
        code[im.tobytes()] = str(c)
pool = np.load(T / 'pool.npz')
kind, I = pool['kind'], pool['images']
font = np.flatnonzero(kind <= 1)                                     # known characters and other font characters
ch = [code.get(I[i].tobytes()) for i in font]
cp = np.array([ord(c) if c and len(c) == 1 else 0 for c in ch])
print(f'{m}: known and font characters in the practice set {len(font)} (known {np.sum(kind == 0)}), with a code point {np.sum(cp > 0)}; code points from {hex(cp[cp > 0].min())} to {hex(cp.max())}')
blocks = [(0x3400, 0x4DBF, 'Extension A'), (0x4E00, 0x9FFF, 'main block'), (0x20000, 0x3FFFF, 'further extensions'), (1, 0x33FF, 'below'), (0xA000, 0x1FFFF, 'other')]
print('   by block:', ', '.join(f'{nm} {np.sum((cp >= a) & (cp <= b))}' for a, b, nm in blocks), '| main block holds 20,992 code points')
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
K = 20
L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / K)).astype('f8'))).astype('f4')
ok = cp > 0
X = d['P'][font[ok]] @ L
c2 = cp[ok]
s = .5 * (X**2).sum(1)
l = (d['Q'] @ L) @ X.T - s
best = c2[l.argmax(1)]
top5 = c2[np.argsort(-l, 1)[:, :5]]
edges = np.arange(0x4E00, 0xA000 + 1, 0x200)
h_real = np.histogram(best, edges)[0]
h_all = np.histogram(c2, edges)[0]
print('   stretch of 512 code points: real shapes whose best character lies there / font characters of the set there / ratio to chance')
exp = h_all / h_all.sum() * h_real.sum()
for a, r, n, e in zip(edges[:-1], h_real, h_all, exp):
    if r >= 6 or (e > 0 and r / max(e, .5) > 2.5 and r >= 4):
        print(f'      {hex(a)}: {r:3d} / {n:4d} / {r / max(e, 1e-9):.1f}')
chi = ((h_real - exp)**2 / np.clip(exp, 1e-9, None))[exp > 0].sum()
rng = np.random.default_rng(0)
sim = []
for _ in range(200):
    hs = np.histogram(rng.choice(c2, len(best)), edges)[0]
    sim.append(((hs - exp)**2 / np.clip(exp, 1e-9, None))[exp > 0].sum())
print(f'   unevenness over the stretches (chi-square): real shapes {chi:.0f}, by chance {np.mean(sim):.0f} +- {np.std(sim):.0f}')
# the same for simulated shapes = font characters plus noise, model taken as right, own image taken out: what ordinary characters would give
v = rng.choice(len(X), 300, replace=False)
y = X[v] + rng.normal(size=(300, X.shape[1])).astype('f4')
ls = y @ X.T - s
ls[np.arange(300), v] = -1e9
hs = np.histogram(c2[ls.argmax(1)], edges)[0]
print(f'   simulated ordinary characters (own image out): unevenness {((hs - exp)**2 / np.clip(exp, 1e-9, None))[exp > 0].sum():.0f}')
print('   best characters of the first 60 real shapes:', ''.join(chr(int(b)) for b in best[:60]))
np.save(f'/tmp/siclink262/bestcp_{m}.npy', best)
