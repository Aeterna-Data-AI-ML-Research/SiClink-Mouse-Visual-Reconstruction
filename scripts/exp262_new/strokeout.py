"""EXP262: eleventh guess about the new Task 4 shapes: ordinary characters with strokes REMOVED, or with a stroke of another character put in ("some differ by only a few local strokes", lighter than training characters, no clean cut).
The 3,500 characters of the hosts' table in the hosts' own pictures. The strokes come from the GlyphWiki skeleton of the same character (gwiki.py): every ink pixel belongs to its nearest stroke; a stroke leaves with its pixels. Centred again afterwards.
No recording is read.      usage: strokeout.py dump.txt      -> /tmp/siclink262/poolso.npz (2,748 training pictures first; code = number of strokes removed, + 100 if one was put in; parent)"""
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
X, code, par = [], [], []
for i in ok:
    seg, D, n = S[i]
    seen = set()
    for r in range(18):
        put = r >= 12
        k = 1 if put else 1 + r % 4
        if n - k < 2:
            continue
        out = tuple(sorted(rng.choice(n, k, replace=False)))
        if out in seen and not put:
            continue
        seen.add(out)
        x = np.where(np.isin(seg, out), 0, lv[i])
        if put:
            j = int(rng.choice(ok))
            q = int(rng.integers(S[j][2]))
            x = np.maximum(x, np.where((S[j][0] == q) & (S[j][1][q] < 4), lv[j], 0))
        x = centre(x.astype('u1'))
        if x is not None:
            X.append(x); code.append(k + 100 * put); par.append(i)
X, code, par = np.stack(X), np.array(code), np.array(par)
tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
np.savez('/tmp/siclink262/poolso.npz', images=np.concatenate([tr, X]), code=np.r_[np.zeros(len(tr), 'i8'), code], parent=np.r_[np.full(len(tr), -1), par])
from PIL import Image
p = rng.choice(ok, 20, replace=False)
rows = [np.concatenate([lv[i] for i in p], 1)] + [np.concatenate([X[(par == i) & (code == c)][0] if ((par == i) & (code == c)).any() else np.zeros((64, 64), 'u1') for i in p], 1) for c in (1, 3, 101)]
Image.fromarray(np.concatenate(rows).astype('u1')).save('/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/strokeout.png')
print(f'{len(X)} pictures ' + str({int(c): int((code == c).sum()) for c in np.unique(code)}) + f', ink {np.mean(X >= 128):.3f} (whole characters {np.mean(lv >= 128):.3f}), {time.time() - t0:.0f} s')
