"""EXP262: third round of possible drawing programs: parts CUT from real characters of the hosts' font at their natural size and place, put together again (beside: left piece of A + right piece of B; above; frame of A + inside of B).
Choice of the pieces: 'chr' every character equally likely (as in the closed fifth guess), 'cmp' every PART equally likely (a list of parts), 'smp' every part of at most 4 strokes equally likely. Second pieces: natural place / moved so that the gap is the usual one.
Mixed: 'whole' the first piece cut from a real character, the second a whole simple character squeezed into the rest of the box. Layouts of the characters from the CJKVI table (diagnosis only). No recording is read.
usage: programs3.py [procs]      -> /tmp/siclink260/poolpg3.npz"""
import sys, time, zipfile, collections
import pgenv
import numpy as np
from multiprocessing import get_context
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from fonts import HOST, U
from programs2 import finish, glyph
OPS = '⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻'; LAYS = {'lr': '⿰', 'tb': '⿱', 'fr': '⿴⿵⿷⿸⿹'}
PROG = [(l, c, s) for l in ('lr', 'tb', 'fr') for c in ('chr', 'cmp', 'smp', 'whole') for s in ('few', 'any')]


def split(s):
    AR = {o: 3 if o in '⿲⿳' else 2 for o in OPS}
    def one(i):
        if i >= len(s): return i
        n = AR.get(s[i], 0); i += 1
        for _ in range(n): i = one(i)
        return i
    o, i = [], 1
    for _ in range(AR[s[0]]): j = one(i); o.append(s[i:j]); i = j
    return o


def full(font, c):
    """glyph on a 2000 x 2000 square, ink box centred, half resolution"""
    t = glyph(font, c); q = Image.new('L', (2000, 2000)); q.paste(t, ((2000 - t.width) // 2, (2000 - t.height) // 2)); return np.asarray(q.resize((1000, 1000), Image.Resampling.BOX))


def cut(x, lay):
    """the two pieces of a character, or None"""
    b = x > 100
    if lay in ('lr', 'tb'):
        p = b.sum(0 if lay == 'lr' else 1); on = np.flatnonzero(p); lo, hi = on[0], on[-1]; k = np.arange(lo + int(.18 * (hi - lo)), lo + int(.75 * (hi - lo))); g = k[p[k] == 0]
        if len(g) < 4: return None
        r = np.split(g, np.flatnonzero(np.diff(g) > 1) + 1); r = max(r, key=len); c = (r[0] + r[-1]) // 2; A, B = x.copy(), x.copy()
        if lay == 'lr': A[:, c:] = 0; B[:, :c] = 0
        else: A[c:] = 0; B[:c] = 0
        return A, B
    l, n = nd.label(b)
    if n < 2: return None
    o = nd.find_objects(l); ys, xs = np.nonzero(b); x0, y0, w, h = xs.min(), ys.min(), np.ptp(xs), np.ptp(ys); f = [i for i, s in enumerate(o) if s[1].start < x0 + .06 * w or s[0].start < y0 + .04 * h and (s[1].stop - s[1].start) > .5 * w]
    if not f or len(f) == n: return None
    M = np.isin(l, np.array(f) + 1); M = nd.binary_dilation(M, iterations=3); A, B = np.where(M, x, 0), np.where(M, 0, x)
    return (A.astype('u1'), B.astype('u1')) if (B > 100).sum() > 800 else None


def work(a):
    p, seed, n, bank, simple = a
    lay, how, few = PROG[p]; r = np.random.default_rng([99, p, seed]); f = ImageFont.truetype(HOST, 1600); o, cache = [], {}
    P1, P2 = bank[lay]                                                    # part -> [(char, strokes of the part)]
    def pick(P, how):
        if how == 'chr': c = [x for v in P.values() for x in v]; return c[r.integers(len(c))]
        ks = [k for k, v in P.items() if len(v) >= (2 if lay == 'fr' else 3) and (how != 'smp' or v[0][1] <= 4)]; v = P[ks[r.integers(len(ks))]]; return v[r.integers(len(v))]
    def pieces(c):
        if c not in cache: cache[c] = cut(full(f, c), lay)
        return cache[c]
    for _ in range(60 * n):
        if len(o) == n: break
        h2 = 'cmp' if how == 'whole' else how; a_, sa = pick(P1, h2); A = pieces(a_)
        if A is None: continue
        if how == 'whole':
            c = simple[r.integers(len(simple))]; box = A[1] > 100; ys, xs = np.nonzero(box); t = glyph(f, c)
            if max(t.width / t.height, t.height / t.width) > 2.5: continue
            B = np.zeros((1000, 1000), 'u1'); B[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = np.asarray(t.resize((np.ptp(xs) + 1, np.ptp(ys) + 1), Image.Resampling.LANCZOS)); sb = 3
        else:
            b_, sb = pick(P2, h2); B = pieces(b_)
            if B is None: continue
            B = B[1]
        if few == 'few' and sa + sb > 8: continue
        A = A[0]
        if (np.minimum(A, B) > 100).sum() > 60: continue
        v = Image.fromarray(np.maximum(A, B)).resize((2000, 2000), Image.Resampling.BILINEAR); o.append(finish(v.crop(v.getbbox())))
    return p, np.stack(o) if o else np.zeros((0, 64, 64), 'u1')


if __name__ == '__main__':
    t0 = time.time(); cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines(); st, ids = {}, {}
    with zipfile.ZipFile(U + '.cache_tmp/Unihan-17.0.0.zip') as z:
        for l in z.read('Unihan_IRGSources.txt').decode().splitlines():
            q = l.split('\t')
            if len(q) == 3 and q[1] == 'kTotalStrokes': st[chr(int(q[0][2:], 16))] = int(q[2].split()[0])
    for l in open('/tmp/siclink262/dl_ids/ids.txt', encoding='utf8'):
        q = l.rstrip('\n').split('\t')
        if len(q) >= 3 and q[0].startswith('U+'): ids[q[1]] = q[2].split('[')[0]
    cp = lambda s: sum(st.get(c, 0) if c not in OPS else 0 for c in s) or 9
    bank = {l: (collections.defaultdict(list), collections.defaultdict(list)) for l in LAYS}; big = [c for c in ids if len(c) == 1 and 0x4e00 <= ord(c) <= 0x9fff]
    for c in big:
        s = ids[c]; lay = next((l for l, o in LAYS.items() if s[0] in o), None)
        if not lay or st.get(c, 99) > 13: continue
        a, b = split(s); bank[lay][0][a].append((c, cp(a))); bank[lay][1][b].append((c, cp(b)))
    bank = {l: (dict(a), dict(b)) for l, (a, b) in bank.items()}; print({l: (len(a), len(b), sum(len(v) for v in a.values())) for l, (a, b) in bank.items()}, flush=True)
    with get_context('spawn').Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as pool: r = pool.map(work, [(p, s, 50, bank, cs[:220]) for p in pgenv.progs(PROG) for s in pgenv.seeds(5)], chunksize=1)
    X, code = np.concatenate([x for _, x in r]), np.concatenate([np.full(len(x), p) for p, x in r]); tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
    np.savez(f'/tmp/siclink260/poolpg3{pgenv.OUT}.npz', images=np.concatenate([tr, X]), code=np.r_[np.full(len(tr), -1), code]); print(np.bincount(code, minlength=len(PROG)))
    if pgenv.OUT: print(f'{len(X)} pictures | {time.time() - t0:.0f}s'); sys.exit()
    Image.fromarray(np.concatenate([np.concatenate(list(X[code == p][:22]), 1) for p in range(len(PROG)) if (code == p).sum() >= 22])).save('/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/poolpg3.png'); print(f'{len(X)} pictures | {time.time() - t0:.0f}s')
