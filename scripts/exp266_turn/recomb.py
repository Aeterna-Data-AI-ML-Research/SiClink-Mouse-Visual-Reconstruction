"""EXP266: do font-like PAIRS built from a shape's own best candidates explain the new shapes exactly? The exact hits of the evening are pairs "radical + simple character" drawn the way a font draws them
(rarehit.py). Font-drawn halves exist inside the ordinary characters of the hosts' font: for every new shape, take its N best ordinary characters that split cleanly into left + right (a blank column) and
its N best that split into top + bottom (a blank row), and join every left part with every right part (every top with every bottom) with the mean of the two gaps, each part at its drawn size and height.
A search around the best candidates of each shape, so it reads the Task 4 test recordings: A DIAGNOSIS on this computer.
usage: recomb.py mouse [N=14] [shapes=0: all; else only the so many shapes whose belief lies most on left-right characters, left-right pairs only, tag 2]     -> /tmp/siclink260/poolrc_{mouse}.npz (2,748 training pictures first; shape = number of the new shape, way 0 left-right / 1 top-bottom, a / b = pool numbers of the two sources)"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 14; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 0
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
z = np.load(T / 'pool.npz'); kind = z['kind'] if 'kind' in z.files else None; I = z['images']
print(m, 'pool files', z.files, flush=True)
n_font = 2748 + 26880; I = I[:n_font]; B = I >= 128


def split(b):                                                    # blank run nearest the middle that leaves two parts of at least 9 pixels; (start, end) of the run or None
    ink = b.any(0); xs = np.flatnonzero(ink); x0, x1 = xs[0], xs[-1]; best = None
    k = x0
    while k <= x1:
        if not ink[k]:
            e = k
            while not ink[e + 1]: e += 1
            if k - x0 >= 9 and x1 - e >= 9:
                c = abs((k + e) / 2 - (x0 + x1) / 2)
                if best is None or c < best[0]: best = (c, k, e + 1)
            k = e + 1
        k += 1
    return None if best is None else (x0, best[1], best[2], x1 + 1)


LR = {i: s for i in range(n_font) if (s := split(B[i])) is not None}; TB = {i: s for i in range(n_font) if (s := split(B[i].T)) is not None}
print(f'ordinary characters that split left-right: {len(LR)}, top-bottom: {len(TB)} of {n_font}', flush=True)
L = np.linalg.cholesky(np.linalg.inv(H @ H.T + np.diag(noise**2 / 20)).astype('f8')).astype('f4'); W = P[:n_font] @ L; e = (Q @ L) @ W.T - .5 * (W**2).sum(1)
isl, ist = np.zeros(n_font, bool), np.zeros(n_font, bool); isl[list(LR)] = True; ist[list(TB)] = True
out, meta, drop = [], [], 0
pp = np.exp((e - e.max(1, keepdims=True)).astype('f8') / 3.5); pp /= pp.sum(1, keepdims=True); mass = pp[:, isl].sum(1); shapes = range(300) if NS == 0 else np.argsort(-mass)[:NS]
if NS: print('shapes:', ' '.join(f'{s}:{mass[s]:.2f}' for s in shapes), flush=True)
for s in shapes:
    for way, ok, sp in ((0, isl, LR), (1, ist, TB))[:1 if NS else 2]:
        top = np.argsort(-np.where(ok, e[s], -1e9))[:N]
        for a in top:
            pa = I[a] if way == 0 else I[a].T; x0, g0, g1, x1 = sp[a]; left = pa[:, x0:g0]
            for b in top:
                if a == b: continue
                pb = I[b] if way == 0 else I[b].T; y0, h0, h1, y1 = sp[b]; right = pb[:, h1:y1]; g = int(round(((g1 - g0) + (h1 - h0)) / 2)); w = left.shape[1] + g + right.shape[1]
                if not 38 <= w <= 54: drop += 1; continue
                v = np.zeros((64, 64), 'u1'); o = (64 - w) // 2; v[:, o:o + left.shape[1]] = left; v[:, o + left.shape[1] + g:o + w] = right
                out.append(v if way == 0 else v.T); meta.append((s, way, a, b))
X = np.stack(out); meta = np.array(meta); key = np.array([hash(x.tobytes()) for x in X]); _, first, inv = np.unique(key, return_index=True, return_inverse=True)
tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
np.savez(f'/tmp/siclink260/poolrc{2 if NS else ""}_{m}.npz', images=np.concatenate([tr, X[first]]), code=np.r_[np.full(len(tr), -1), np.arange(len(first))], meta=meta, inv=inv)
print(f'{len(X)} joined pictures ({drop} dropped for their width), {len(first)} different | ink {(X >= 128).mean():.3f}, width {(X >= 128).any(1).sum(1).mean():.1f}, height {(X >= 128).any(2).sum(1).mean():.1f}', flush=True)
from PIL import Image
S = np.zeros((4 * 66, 16 * 66), 'u1')
for r, s in enumerate((5, 3, 210, 100) if NS == 0 else list(shapes[:4])):
    k = np.flatnonzero(meta[:, 0] == s)[::max(1, (meta[:, 0] == s).sum() // 16)][:16]
    for c, t in enumerate(k): S[r * 66 + 1:r * 66 + 65, c * 66 + 1:c * 66 + 65] = X[t]
Image.fromarray(S).save(f'/tmp/siclink262/recomb_examples_{m}.png')
