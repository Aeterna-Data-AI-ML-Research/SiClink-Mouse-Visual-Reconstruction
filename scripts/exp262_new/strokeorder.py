"""EXP262: thirteenth guess about the new Task 4 shapes: UNFINISHED characters, the first k strokes of an ordinary character in writing order (light, natural, families that share parts, near-twins); as a comparison the last strokes only.
Pictures: the hosts' own, 3,500 characters of the table; strokes and their order from the GlyphWiki skeleton (as strokeout.py). No recording is read.
usage: strokeorder.py dump.txt      -> /tmp/siclink260/poolpx.npz (2,748 training pictures first; code 200 + k: first k strokes, 300 + k: without the first k; parent, share of strokes left)"""
import sys
import time
import numpy as np
import gwiki
t0 = time.time()
U = '/Volumes/pics/kaggle/SiClink/Untitled/'
cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:3500]
lv = np.load(U + 'runs/exp227_cleanroom_t1/level1.npy')
gwiki.G.update(gwiki.load(sys.argv[1]))
G = gwiki.G
rng = np.random.default_rng(11)
yy, xx = np.mgrid[:64, :64]


def segment(i):
    """stroke number of every pixel of picture i"""
    h = f'u{ord(cs[i]):04x}'
    st = gwiki.strokes(G.get(h + '-g', G.get(h, '')))
    if not 3 <= len(st) <= 30:
        return None
    P = []
    for t, a, b, p in st:
        L = gwiki.path(t, a, b, p.astype(float), 8.)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
        u = np.linspace(0, s[-1], 25)
        P.append(np.stack([np.interp(u, s, L[:, 0]), np.interp(u, s, L[:, 1])], 1))
    P = np.stack(P)                                                    # strokes, 25, 2
    ink = lv[i] >= 100
    y, x = np.nonzero(ink)
    lo, hi = P.min((0, 1)), P.max((0, 1))
    P = (P - lo) / np.maximum(hi - lo, 1) * ([x.max() - x.min() - 3, y.max() - y.min() - 3]) + [x.min() + 1.5, y.min() + 1.5]      # onto the ink box of the hosts' picture
    D = np.sqrt((P[:, :, 0, None, None] - xx)**2 + (P[:, :, 1, None, None] - yy)**2).min(1)
    return D.argmin(0), D, len(st)


def centre(x):
    y_, x_ = np.nonzero(x >= 60)
    if len(y_) < 25:
        return None
    dy, dx = round((63 - y_.min() - y_.max()) / 2), round((63 - x_.min() - x_.max()) / 2)
    o = np.zeros_like(x)
    a = x[max(-dy, 0):64 - max(dy, 0), max(-dx, 0):64 - max(dx, 0)]
    o[max(dy, 0):max(dy, 0) + a.shape[0], max(dx, 0):max(dx, 0) + a.shape[1]] = a
    return o


S = [segment(i) for i in range(3500)]
ok = [i for i in range(3500) if S[i] is not None]
print(f'{len(ok)} characters with strokes, {time.time() - t0:.0f} s', flush=True)
X, code, par, left = [], [], [], []
for i in ok:
    seg, D, n = S[i]
    for k in range(2, n):
        for c, keep in ((200 + k, seg < k), (300 + k, seg >= k)):
            m_ = k if c < 300 else n - k
            if m_ < 2:
                continue
            x = centre(np.where(keep, lv[i], 0).astype('u1'))
            if x is not None:
                X.append(x); code.append(c); par.append(i); left.append(m_ / n)
X, code, par, left = np.stack(X), np.array(code), np.array(par), np.array(left)
# near copies out (also of whole characters): same picture up to 3% of the ink
b = np.packbits(np.concatenate([lv, X]) >= 128, axis=-1).reshape(len(lv) + len(X), -1)
seen, keep = {b[i].tobytes() for i in range(len(lv))}, []
for i in range(len(X)):
    t = b[len(lv) + i].tobytes()
    if t not in seen:
        seen.add(t); keep.append(i)
X, code, par, left = X[keep], code[keep], par[keep], left[keep]
tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
z = np.zeros(len(tr), 'i8')
np.savez('/tmp/siclink260/poolpx.npz', images=np.concatenate([tr, X]), code=np.r_[z, code], parent=np.r_[z - 1, par], left=np.r_[z + 1., left])
from PIL import Image
p = rng.choice(ok, 24, replace=False); rows = [np.concatenate([lv[i] for i in p], 1)]
for lo, hi in ((200, 300), (300, 400)):
    for f in (.4, .7):
        r = []
        for i in p:
            q = np.flatnonzero((par == i) & (code >= lo) & (code < hi)); r.append(X[q[np.abs(left[q] - f).argmin()]] if len(q) else np.zeros((64, 64), 'u1'))
        rows.append(np.concatenate(r, 1))
Image.fromarray(np.concatenate(rows).astype('u1')).save('/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/strokeorder.png')
ink = np.mean(X >= 128, (1, 2))
print(f'{len(X)} pictures: first strokes {np.sum(code < 300)}, last strokes {np.sum(code >= 300)}; ink {ink.mean():.3f}, between .13 and .19: {np.mean((ink > .13) & (ink < .19)):.0%} | {time.time() - t0:.0f} s')
