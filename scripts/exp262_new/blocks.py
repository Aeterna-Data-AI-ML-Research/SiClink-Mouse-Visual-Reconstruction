"""EXP262: in which Unicode blocks do the font characters lie that explain the new Task 4 shapes? The extension blocks hold rare variant forms (near twins) and many simple signs.
Belief (temperature 1) and best image among the named font characters of the practice set, by block, against the block's share of those characters; check characters as control.
A DIAGNOSIS on this computer; nothing is fitted.      usage: blocks.py mouse"""
import sys
import numpy as np
from pathlib import Path
R0 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R0 / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]
rng = np.random.default_rng(3)
U = Path('/Volumes/pics/kaggle/SiClink/Untitled/runs/exp227_cleanroom_t1')
code = {}
for f in sorted(U.glob('rest*.npz')):
    z = np.load(f)
    for c, im in zip(z['chars'], z['images']):
        code[im.tobytes()] = ord(str(c))
pool = np.load(T / 'pool.npz')
kind, I = pool['kind'], pool['images']
cp = np.array([code.get(I[i].tobytes(), 0) if kind[i] == 1 else 0 for i in range(len(I))])
ink = (I >= 128).mean((1, 2))
del I
B = [('main block', 0x4E00, 0x9FFF), ('Extension A', 0x3400, 0x4DBF), ('Extension B', 0x20000, 0x2A6DF), ('Extensions C to F', 0x2A700, 0x2EBEF), ('compatibility forms', 0xF900, 0xFAFF), ('compatibility supplement', 0x2F800, 0x2FA1F),
     ('radicals and strokes', 0x2E80, 0x31EF), ('Korean', 0xAC00, 0xD7AF), ('kana', 0x3040, 0x30FF)]
blk = np.full(len(cp), -1)
for k, (_, a, b) in enumerate(B):
    blk[(cp >= a) & (cp <= b)] = k
named = cp > 0
print(f'{m}: named font characters {named.sum()}; by block: ' + ', '.join(f'{B[k][0]} {np.sum(blk == k)}' for k in range(len(B))) + f', other {np.sum(named & (blk < 0))}', flush=True)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], d['held'], d['Q']
f = np.load(T / f'f_{m}_6.npz')
Z = (f['te'].astype('f4').reshape(-1, f['te'].shape[2]) @ d['lin']).reshape(300, 20, -1) + d['off']
q5 = np.stack([Z[i, rng.choice(20, 5, replace=False)].mean(0) for i in range(300)])


def run(q, K):
    A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K))
    PA = P[named] @ A
    e = q @ PA.T - .5 * (PA * P[named]).sum(1)
    w = np.exp(e - e.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    return w, e.argmax(1)


bn, inkn = blk[named], ink[named]
res = [run(Y[held], 5), run(q5, 5), run(Q, 20)]
print('   block: share of the characters | belief and best image: check characters (5 repeats) | real shapes (5) | real shapes (20)')
for k in list(range(len(B))) + [-1]:
    s = bn == k
    if s.sum() < 20:
        continue
    print(f'   {(B[k][0] if k >= 0 else "other"):26s} {s.mean():6.1%} (ink {inkn[s].mean():.3f}) | ' + ' | '.join(f'{w[:, s].sum(1).mean():6.1%} {np.mean(s[b]):6.1%}' for w, b in res), flush=True)
lo = inkn < .19
print('   among characters with ink below .19 only:')
for k in list(range(len(B))) + [-1]:
    s = (bn == k) & lo
    if s.sum() < 20:
        continue
    print(f'   {(B[k][0] if k >= 0 else "other"):26s} {s.sum() / lo.sum():6.1%} | ' + ' | '.join(f'{(w[:, s].sum(1) / w[:, lo].sum(1).clip(1e-9)).mean():6.1%}' for w, b in res), flush=True)
w, b = res[2]
cpn = cp[named]
eb = np.flatnonzero((bn[b] == 2) | (bn[b] == 3))
print(f'   real shapes whose best font character is in Extension B to F: {len(eb)}: ' + ' '.join(chr(cpn[b[i]]) + f'{cpn[b[i]]:X}' for i in eb[:60]))
