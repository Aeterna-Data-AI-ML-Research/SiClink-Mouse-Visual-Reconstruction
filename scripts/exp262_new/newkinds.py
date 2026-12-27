"""EXP262: three more KINDS of invented shapes for the broad practice set (broadgpu.py: more kinds help shapes of a sort nobody thought of). Built from stroke skeletons (GlyphWiki, data free for any use) of the hosts' table of 3,500
characters and drawn by gwiki.py with one stroke width, so all edges are clean (a first version cut the pixels and left ragged edges). No recording is read.
  1 mixed     the first strokes of one character and the last strokes of another, where they were, if they hardly touch: new neighbours without a clean cut
  2 altered   one to three neighbouring strokes of a character moved, mirrored, or exchanged for a stroke group of another character: differs by some local strokes only
  3 replaced  the box of a stroke group filled with a whole simple character (at most 6 strokes)
usage: newkinds.py dump.txt [each=30000] [procs=4]      -> /tmp/siclink260/poolnk.npz (2,748 training pictures first; code = kind)"""
import sys, time
import numpy as np
from multiprocessing import get_context
from PIL import Image, ImageDraw
import gwiki
U = '/Volumes/pics/kaggle/SiClink/Untitled/'
Z = gwiki.S


def render(st):
    w = max(13.2 - .2 * (len(st) - 8), 6.); im = Image.new('L', (int(280 * Z),) * 2); dr = ImageDraw.Draw(im)
    for t, h, e, P in st:
        dr.line([tuple(x) for x in (gwiki.path(t, h, e, P.astype(float), w) + 40) * Z], fill=255, width=max(int(round(w * Z)), 1), joint='curve')
    b = im.getbbox(); side = int(round(250 * .94 * Z))
    if b is None or max(b[2] - b[0], b[3] - b[1]) > side * .78 or max(b[2] - b[0], b[3] - b[1]) < side * .52: return None
    tile = im.crop(b); v = Image.new('L', (side, side)); v.paste(tile, ((side - tile.width) // 2, (side - tile.height) // 2))
    x = np.asarray(v.resize((64, 64), Image.Resampling.LANCZOS)); k = np.mean(x >= 128)
    return x if .09 < k < .24 else None


def cells(st, g=11.):
    """grid cells (11 units) the strokes run through"""
    o = set()
    for t, h, e, P in st:
        L = gwiki.path(t, 0, 0, P.astype(float), 8.)
        for a, b in zip(L[:-1], L[1:]):
            n = int(np.linalg.norm(b - a) / 5) + 1
            for u in np.linspace(0, 1, n + 1): o.add(tuple(((a + (b - a) * u) // g).astype(int)))
    return o


def bb(st):
    P = np.concatenate([q[3] for q in st]); return P.min(0).astype(float), P.max(0).astype(float)


def into(st, lo, hi):
    a, b = bb(st); s = (hi - lo) / np.maximum(b - a, 1)
    return [(t, h, e, (P - a) * s + lo) for t, h, e, P in st]


free = lambda a, b, m: len(cells(a) & cells(b)) <= m * min(len(cells(a)), len(cells(b)))


def mixed(r, C, small):
    A, B = C[r.integers(len(C))], C[r.integers(len(C))]
    p, q = A[:r.integers(1, len(A))], B[r.integers(1, len(B)):]
    return p + q if 3 <= len(p) + len(q) <= 14 and free(p, q, .1) else None


def altered(r, C, small):
    A = C[r.integers(len(C))]; n = len(A); k = int(r.integers(1, min(4, n - 1))); a = int(r.integers(0, n - k + 1)); g, rest = A[a:a + k], A[:a] + A[a + k:]
    how = r.integers(3)
    if how == 0:
        d = r.uniform(-42, 42, 2)
        if np.abs(d).max() < 14: return None
        g = [(t, 0, 0 if e in (32, 2, 3) else e, P + d) for t, h, e, P in g]
    elif how == 1:
        lo, hi = bb(g); f = np.array([1, 0]) if r.random() < .6 else np.array([0, 1])
        g = [(t, 0, 0, np.where(f, lo + hi - P, P)) for t, h, e, P in g]
    else:
        B = C[r.integers(len(C))]; b = int(r.integers(0, max(1, len(B) - k + 1))); h_ = B[b:b + k]; lo, hi = bb(g); l2, h2 = bb(h_)
        c = (lo + hi) / 2; s = np.maximum(h2 - l2, 1) / 2 * min(1.3, float(np.linalg.norm(hi - lo) / max(np.linalg.norm(h2 - l2), 1))); g = into(h_, c - s, c + s)
    return rest + g if free(rest, g, .45) else None


def replaced(r, C, small):
    A = C[r.integers(len(C))]; n = len(A)
    if n < 4: return None
    k = int(r.integers(2, n - 1)); g, rest = (A[:k], A[k:]) if r.random() < .5 else (A[-k:], A[:-k]); lo, hi = bb(g)
    if min(hi - lo) < 45: return None
    B = into(small[r.integers(len(small))], lo, hi)
    return rest + B if len(rest) + len(B) <= 14 and free(rest, B, .12) else None


def work(a):
    kind, seed, n, C, small = a
    r = np.random.default_rng([kind, seed]); f = (mixed, altered, replaced)[kind - 1]; o = []
    for _ in range(40 * n):
        s = f(r, C, small)
        if s is None: continue
        x = render(s)
        if x is not None: o.append(x)
        if len(o) == n: break
    return kind, np.stack(o)


if __name__ == '__main__':
    t0 = time.time(); arg = dict(each='30000', procs='4'); arg.update(a.split('=') for a in sys.argv[2:])
    cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:3500]
    lv = np.load(U + 'runs/exp227_cleanroom_t1/level1.npy')
    gwiki.G.update(gwiki.load(sys.argv[1])); G = gwiki.G
    C = [gwiki.strokes(G.get(f'u{ord(c):04x}-g', G.get(f'u{ord(c):04x}', ''))) for c in cs]
    C = [s for s in C if 3 <= len(s) <= 14]; small = [s for s in C if len(s) <= 6 and max(np.ptp(np.concatenate([q[3] for q in s]), 0)) > 100]
    print(f'{len(C)} characters of 3 to 14 strokes, {len(small)} simple ones | {time.time() - t0:.0f}s', flush=True)
    each, step = int(arg['each']), 500
    with get_context('spawn').Pool(int(arg['procs'])) as pool:
        R = pool.map(work, [(k, s, step, C, small) for k in (1, 2, 3) for s in range(each // step)], chunksize=1)
    X, code = np.concatenate([x for _, x in R]), np.concatenate([np.full(len(x), k) for k, x in R])
    seen, keep = {np.packbits(v >= 128).tobytes() for v in lv}, []
    for i, v in enumerate(X):
        h = np.packbits(v >= 128).tobytes()
        if h not in seen: seen.add(h); keep.append(i)
    X, code = X[keep], code[keep]
    tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
    np.savez('/tmp/siclink260/poolnk.npz', images=np.concatenate([tr, X]), code=np.r_[np.zeros(len(tr), 'i8'), code])
    rng = np.random.default_rng(1)
    Image.fromarray(np.concatenate([np.concatenate(X[rng.choice(np.flatnonzero(code == c), 25, replace=False)], 1) for c in (1, 1, 2, 2, 3, 3)])).save('/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/newkinds.png')
    print('pictures', {c: int((code == c).sum()) for c in (1, 2, 3)}, 'ink', {c: round(float(np.mean(X[code == c] >= 128)), 3) for c in (1, 2, 3)}, f'| {time.time() - t0:.0f}s')
