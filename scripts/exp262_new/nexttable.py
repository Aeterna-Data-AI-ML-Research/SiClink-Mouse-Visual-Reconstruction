"""EXP262: are the 600 new shapes of Task 4 simply later entries of the official character table (General Standard Chinese Characters, 8,105 entries)?
The training and Task 1 characters are its first 3,088 entries. A DIAGNOSIS on this computer: nothing goes back into a model, weight or drawing.
For every real shape: which font character of the practice set explains its response best, and where in the table is that character? Compared with the share of each part of the table among the
font characters (what chance alone gives) and with simulated shapes (a font character of that part plus noise, the model taken as right).
usage: nexttable.py mouse table.txt"""
import sys
import numpy as np
from pathlib import Path
from scipy.special import logsumexp
sys.path.insert(0, '/tmp/siclink262/scripts/exp260_task4')
from dec import T, data
m = sys.argv[1]
tgh = {c: i + 1 for i, c in enumerate(Path(sys.argv[2]).read_text())}
U = Path('/Volumes/pics/kaggle/SiClink/Untitled/runs/exp227_cleanroom_t1')
code = {}
for f in sorted(U.glob('rest*.npz')):
    z = np.load(f)
    for c, im in zip(z['chars'], z['images']):
        code[im.tobytes()] = str(c)
pool = np.load(T / 'pool.npz')
kind, I = pool['kind'], pool['images']
font = np.flatnonzero(kind == 1)
ch = [code.get(I[i].tobytes()) for i in font]
idx = np.array([tgh.get(c, 0) if c else -1 for c in ch])            # place in the table, 0 = a character outside the table, -1 = no code found
print(f'{m}: font characters {len(font)}, with a code {np.sum(idx >= 0)}, in the table {np.sum(idx > 0)}', flush=True)
edges = [(3089, 3500, 'level 1, entries 3,089 to 3,500'), (3501, 3688, 'level 2, entries 3,501 to 3,688'), (3689, 5000, 'level 2, 3,689 to 5,000'), (5001, 6500, 'level 2, 5,001 to 6,500'),
         (6501, 8105, 'level 3'), (1, 3088, 'entries 1 to 3,088 (look-alikes left in)'), (0, 0, 'characters outside the table'), (-1, -1, 'no code')]
part = np.full(len(font), -1)
for k, (a, b, _) in enumerate(edges):
    part[(idx >= a) & (idx <= b)] = k
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P = d['P'][font]
K = 20
L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / K)).astype('f8'))).astype('f4')
X = P @ L
s = .5 * (X**2).sum(1)
Xall = d['P'] @ L
sall = .5 * (Xall**2).sum(1)
rng = np.random.default_rng(0)


def stats(y, name):
    l = y @ X.T - s                                                  # [shape, font character], nats at temperature 1
    best = l.argmax(1)
    srt = np.sort(l, 1)
    la = y @ Xall.T - sall
    bk = kind[la.argmax(1)]
    out = [f'{name} ({len(y)}): best of all practice images is a known character {np.mean(bk == 0):.0%}, font {np.mean(bk == 1):.0%}, two halves {np.mean(bk == 2):.0%}, strokes {np.mean(bk == 3):.0%} | best font character leads the second by {np.median(srt[:, -1] - srt[:, -2]):.1f} nats (median), the 100th by {np.median(srt[:, -1] - srt[:, -100]):.1f}']
    for t in (1., 3.5):
        p = np.exp(l / t - logsumexp(l / t, 1, keepdims=True))
        out.append(f'   temperature {t}: ' + ' | '.join(f'{nm.split(",")[0] if k else nm}: best {np.mean(part[best] == k):.1%}, belief {p[:, part == k].sum(1).mean():.1%} (chance {np.mean(part == k):.1%})' for k, (_, _, nm) in enumerate(edges) if np.any(part == k)))
    print('\n'.join(out), flush=True)
    return best


b = stats(d['Q'] @ L, 'real shapes')
print('   distinct best font characters among the real shapes:', len(set(b.tolist())), '| in the table by thousands:', np.bincount(np.clip(idx[b], 0, None) // 1000, minlength=9).tolist(), '(0 also holds the characters outside the table)')
for k in (0, 1, 3, 6):
    v = rng.choice(np.flatnonzero(part == k), min(300, int(np.sum(part == k))), replace=False)
    stats(X[v] + rng.normal(size=(len(v), X.shape[1])).astype('f4'), f'simulated from {edges[k][2]}')
