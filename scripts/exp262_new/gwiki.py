"""EXP262: further REAL glyphs for the Task 4 practice set, most of them without a character code: GlyphWiki (glyphwiki.org, data free for any use, copy of December 26, 2026), 2.1 million skeletons in KAGE notation.
Own small sans-serif renderer (strokes of one width, as the hosts' font), then the hosts' recipe (ink box centred on a square whose side is 1.25 em, reduced to 64). No outside program is run and no recording is read.
Left out: user pages, aliases of another glyph, half finished ones (over 40 strokes or empty), pictures without Chinese strokes (letters, Hangul), repeats of a picture.
usage: gwiki.py check dump.txt          stroke width and size against the hosts' pictures of 400 ordinary characters
       gwiki.py make dump.txt procs out.npz"""
import re
import sys
import time
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw
S = 3.0                                 # drawing scale: 200 units -> 600 px
G = {}


def load(path):
    g = {}
    for l in open(path, encoding='utf8'):
        p = l.split('|')
        if len(p) == 3:
            n, d = p[0].strip(), p[2].strip()
            if d and '_' not in n:
                g[n] = d
    return g


def stretch(dp, sp, p, lo, hi):
    if p < sp + 100:
        p1, p3, p2, p4 = lo, lo, sp + 100, dp + 100
    else:
        p1, p3, p2, p4 = sp + 100, dp + 100, hi, hi
    return p3 if p2 == p1 else np.floor((p - p1) / (p2 - p1) * (p4 - p3) + p3)


def strokes(d, depth=0):
    """list of (type, head, tail, points [k, 2])"""
    out = []
    if depth > 12:
        return out
    for s in d.split('$'):
        f = s.split(':')
        try:
            t = int(float(f[0]))
            if t == 99:
                n = f[7].split('@')[0]
                if n not in G:
                    raise KeyError(n)
                sub = strokes(G[n], depth + 1)
                x1, y1, x2, y2 = (float(v) for v in f[3:7])
                sx, sy = float(f[1]), float(f[2])
                a, b = (float(f[9]), float(f[10])) if len(f) > 10 and f[9] and f[10] else (0., 0.)
                if (sx or sy) and sub:
                    if sx > 100:
                        sx -= 200
                    else:
                        a = b = 0.
                    P = np.concatenate([q[3] for q in sub])
                    lo, hi = P.min(0), P.max(0)
                for k, h, e, P in sub:
                    P = P.copy()
                    if sx or sy:
                        P = np.array([[stretch(sx, a, x, lo[0], hi[0]), stretch(sy, b, y, lo[1], hi[1])] for x, y in P])
                    out.append((k, h, e, np.array([x1, y1]) + P * np.array([x2 - x1, y2 - y1]) / 200))
            elif t % 100 in (1, 2, 3, 4, 6, 7):
                t %= 100
                k = {1: 2, 2: 3, 3: 3, 4: 3, 6: 4, 7: 4}[t]
                v = [float(x) for x in f[3:3 + 2 * k]]
                if len(v) == 2 * k:
                    out.append((t, int(float(f[1])) % 100, int(float(f[2])) % 100, np.array(v).reshape(k, 2)))
        except (ValueError, IndexError):
            continue
    return out


Q = np.linspace(0, 1, 13)[:, None]
quad = lambda a, b, c: (1 - Q)**2 * a + 2 * Q * (1 - Q) * b + Q**2 * c
cub = lambda a, b, c, d: (1 - Q)**3 * a + 3 * Q * (1 - Q)**2 * b + 3 * Q**2 * (1 - Q) * c + Q**3 * d


def path(t, h, e, P, w):
    M = 10.
    if t == 1:
        L = [P[0], P[1]]
        if e == 4 and abs(P[1][0] - P[0][0]) < 30:                         # hook to the left
            c = P[1]
            L = [P[0], c - [0, M]] + list(quad(c - [0, M], c, c - [2 * M, M * .5]))
            return np.array(L)
    elif t == 2:
        L = list(quad(*P))
        if e == 5:
            L += list(quad(P[2], P[2] + [M * .8, 0], P[2] + [M * .8, -2 * M]))
        elif e == 4:
            L += [P[2] + [-2 * M, -M * .5]]
    elif t == 3 or t == 4:
        r = min(M if t == 3 else 3 * M, np.linalg.norm(P[1] - P[0]) * .6, np.linalg.norm(P[2] - P[1]) * .6)
        u, v = (P[0] - P[1]) / max(np.linalg.norm(P[0] - P[1]), 1e-6), (P[2] - P[1]) / max(np.linalg.norm(P[2] - P[1]), 1e-6)
        L = [P[0]] + list(quad(P[1] + u * r, P[1], P[1] + v * r)) + [P[2]]
        if e == 5:
            L = L[:-1] + list(quad(P[2] - v * M, P[2] + v * M * .5, P[2] + v * M * .5 + [0, -2 * M]))
        elif e == 4:
            L += [P[2] + [-2 * M, -M * .5]]
        return ext(np.array(L), h, 0, w)
    elif t == 6:
        L = list(cub(*P))
        if e == 5:
            L += list(quad(P[3], P[3] + [M * .8, 0], P[3] + [M * .8, -2 * M]))
        elif e == 4:
            L += [P[3] + [-2 * M, -M * .5]]
    else:
        L = [P[0]] + list(quad(*P[1:]))
    return ext(np.array(L), h, 0 if e in (4, 5) else e, w)


def ext(L, h, e, w):
    """ends that join another stroke reach to its far side"""
    for i, j, k in ((0, 1, h), (-1, -2, e)):
        if k % 10 in (2, 3) and len(L) > 1:
            u = L[i] - L[j]
            n = np.linalg.norm(u)
            if n > 1e-6:
                L[i] = L[i] + u / n * w / 2
    return L


def draw(d, w0, w1, em):
    st = strokes(d)
    if not st or len(st) > 40:
        return None
    w = max(w0 - w1 * (len(st) - 8), 6.)                                     # denser characters have thinner strokes
    im = Image.new('L', (int(280 * S), int(280 * S)))
    dr = ImageDraw.Draw(im)
    for t, h, e, P in st:
        L = (path(t, h, e, P.astype(float), w) + 40) * S
        dr.line([tuple(x) for x in L], fill=255, width=max(int(round(w * S)), 1), joint='curve')
    b = im.getbbox()
    side = int(round(250 * em * S))                                          # 1.25 em
    if b is None or b[2] - b[0] > side or b[3] - b[1] > side:
        return None
    tile = im.crop(b)
    v = Image.new('L', (side, side))
    v.paste(tile, ((side - tile.width) // 2, (side - tile.height) // 2))
    return np.asarray(v.resize((64, 64), Image.Resampling.LANCZOS))


def one(a):
    n, w0, w1, em = a
    try:
        x = draw(G[n], w0, w1, em)
        return None if x is None else x.tobytes()
    except (KeyError, RecursionError, ValueError, ZeroDivisionError, OverflowError):
        return None


if __name__ == '__main__':
    t0 = time.time()
    G.update(load(sys.argv[2]))
    print(f'{len(G)} skeletons read, {time.time() - t0:.0f} s', flush=True)
    if sys.argv[1] == 'check':
        U = '/Volumes/pics/kaggle/SiClink/Untitled/'
        cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:3500]
        lv = np.load(U + 'runs/exp227_cleanroom_t1/level1.npy').astype('f4')
        k = np.random.default_rng(0).choice(3500, 250, replace=False)
        nm = [(f'u{ord(cs[i]):04x}-g' if f'u{ord(cs[i]):04x}-g' in G else f'u{ord(cs[i]):04x}') for i in k]
        c = lambda a, b: np.mean([np.corrcoef(x.ravel(), y.ravel())[0, 1] for x, y in zip(a, b)])
        for w0, w1, em in ((13, .2, .92), (12.5, .2, .92), (12.5, .2, .9), (12, .2, .88), (13, .25, .9)):
            t1 = time.time()
            X = [draw(G[n], w0, w1, em) if n in G else None for n in nm]
            ok = [i for i in range(len(k)) if X[i] is not None]
            A, B = np.stack([X[i] for i in ok]).astype('f4'), lv[k[ok]]
            print(f'width {w0} - {w1} per stroke, em {em}: {len(ok)} of {len(k)} drawn, {(time.time() - t1) / len(k) * 1e3:.1f} ms each; ink {np.mean(A >= 128):.3f} (hosts {np.mean(B >= 128):.3f}); correlation with the hosts\' picture {c(A, B):.3f}; ink of light / dense third {np.mean(A[np.argsort(B.mean((1, 2)))[:80]] >= 128):.3f} / {np.mean(A[np.argsort(B.mean((1, 2)))[-80:]] >= 128):.3f} (hosts {np.mean(np.sort(B.mean((1, 2)))[:0]) if 0 else np.mean(B[np.argsort(B.mean((1, 2)))[:80]] >= 128):.3f} / {np.mean(B[np.argsort(B.mean((1, 2)))[-80:]] >= 128):.3f})', flush=True)
        X = [draw(G[n], 12.5, .2, .9) for n in nm[:12]]
        s = np.concatenate([np.concatenate([x if x is not None else np.zeros((64, 64), 'u1') for x in X], 1), np.concatenate(list(lv[k[:12]].astype('u1')), 1)])
        Image.fromarray(s).resize((s.shape[1] * 2, s.shape[0] * 2)).save('/tmp/siclink262/gwiki_check.png')
        sys.exit()
    w0, w1, em = (float(x) for x in sys.argv[5:8]) if len(sys.argv) > 7 else (14., .2, 1.)
    han = re.compile(r'u(2e[89a-f][0-9a-f]|2f[0-9a-d][0-9a-f]|2ff[0-9a-f]|3[4-9a-f][0-9a-f]{2}|[4-9][0-9a-f]{3}|f[9a][0-9a-f]{2}|2[0-9a-f]{4}|3[0-3][0-9a-f]{3})(-|$)')
    other = re.compile(r'(koseki|dkw|zihai|cdp|cdpo|cbeta|gt|toki|juki|sawn|sawndip|akr|jgj|twedu|tudien|sat|irg|extd|extf|utc|waseikanji|unstable|kx|gnlk|nyukan|heisei|jmj|ebag|gb|hk|j78|tron|kc|k\d|t\d|v\d|g\d)')
    names = [n for n, d in G.items() if (han.match(n) or (not n.startswith('u') and other.match(n)) or n.startswith('unstable')) and not (d.count('$') == 0 and d.startswith('99:0:0:0:0:200:200:'))
             and not re.search(r'-(0[1-9]|1[0-9])(-|$)', n)]                 # -01 to -19: the squeezed part forms (left side, top ...)
    print(f'{len(names)} glyphs to draw', flush=True)
    seen, X, N = set(), [], []
    with Pool(int(sys.argv[3])) as pool:
        for n, b in zip(names, pool.imap(one, [(n, w0, w1, em) for n in names], chunksize=200)):
            if b is not None and b not in seen:
                seen.add(b); X.append(np.frombuffer(b, 'u1').reshape(64, 64)); N.append(n)
    X = np.stack(X)
    np.savez(sys.argv[4], images=X, name=np.array(N))
    print(f'{len(X)} different pictures, ink {np.mean(X[::50] >= 128):.3f}, {time.time() - t0:.0f} s', flush=True)
