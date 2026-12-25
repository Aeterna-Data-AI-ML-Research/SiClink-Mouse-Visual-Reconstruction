"""EXP260: practice images for the drawing network, all 64 x 64 in the style of the competition (white on black).
 kind 0: the 2,748 training characters (order of pictures.npz)      kind 1: other characters of the open-licence font Source Han Sans SC (EXP227 renders)
 kind 2: made-up glyphs, halves of two different characters         kind 3: made-up glyphs, 2 to 14 random strokes
The 340 Task 1 characters are left out everywhere (also the font images that look the same), so the rehearsal stays honest.
writes /tmp/siclink260/pool.npz: images u1, kind      usage: pool.py"""
import time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
U = Path('/Volumes/pics/kaggle/SiClink/Untitled')
R = Path(__file__).resolve().parents[2]
OUT = Path('/tmp/siclink260')


def strokes(seed):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(250):
        S = 8
        im = Image.new('L', (64 * S, 64 * S))
        d = ImageDraw.Draw(im)
        w = r.uniform(2.6, 5.2) * S
        lo, hi = 4, 60
        for _ in range(r.integers(2, 15)):
            t = r.random()
            a = r.uniform(lo, hi, 2)
            L = r.uniform(8, 50)
            ang = r.choice([0, 90]) + r.normal(0, 2) if t < .62 else r.uniform(0, 180)
            v = L * np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))])
            p = [a, a + v]
            if r.random() < .25:                               # a bend, as in hooks and corners
                b = ang + r.choice([-90, 90, -45, 45])
                p.append(p[-1] + r.uniform(5, 25) * np.array([np.cos(np.deg2rad(b)), np.sin(np.deg2rad(b))]))
            if r.random() < .15:                               # a curve
                k = r.normal(0, .25)
                n = np.array([-v[1], v[0]])
                p = [a + v * s + n * k * 4 * s * (1 - s) for s in np.linspace(0, 1, 9)]
            q = [tuple(np.clip(x, lo, hi) * S) for x in p]
            d.line(q, fill=255, width=int(w * r.uniform(.8, 1.1)), joint='curve')
        out.append(np.asarray(im.resize((64, 64), Image.Resampling.LANCZOS)))
    return np.stack(out)


def cut(x, axis):
    """the emptiest line near the middle: (position, share of the ink on that line)"""
    p = (x >= 128).sum(2 if axis == 0 else 1).astype('f4')      # [n, 64]: ink per row (axis 0) or column (axis 1)
    q = p[:, 20:45] + .02 * np.abs(np.arange(20, 45) - 32)
    k = q.argmin(1)
    return k + 20, p[np.arange(len(x)), k + 20]


if __name__ == '__main__':
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    pics = np.load(U / 'data/official_dataset/train/pictures.npz')['images']
    ch, im = [], []
    for f in sorted((U / 'runs/exp227_cleanroom_t1').glob('rest*.npz')):
        z = np.load(f)
        o = [ord(c) for c in z['chars']]
        k = np.array([0x4e00 <= c <= 0x9fff or 0x3400 <= c <= 0x4dbf or 0x20000 <= c <= 0x323af for c in o])
        ch.append(z['chars'][k])
        im.append(z['images'][k])
    im = np.concatenate(im + [np.load(U / 'runs/exp227_cleanroom_t1/first.npy')])
    t1 = np.load(R / 'runs/exp257_t1_clean/t1_order.npz')['images']
    f = lambda a: (np.asarray(a) >= 128).reshape(len(a), -1).astype('f4')

    def nearest(a, b):                                          # smallest number of different pixels to any image of b
        A, B = f(a), f(b)
        return (A.sum(1)[:, None] + B.sum(1)[None] - 2 * A @ B.T).min(1)
    im = im[(nearest(im, t1) > 60) & (nearest(im, pics) > 12)]
    print('font characters kept', len(im), f'| {time.time() - t0:.0f}s')
    rng = np.random.default_rng(1)
    base = np.concatenate([pics, im])
    mix = []
    for axis in (0, 1):
        pos, ink = cut(base, axis)
        ok = np.flatnonzero(ink <= 2)
        a, b = rng.choice(ok, 9000), rng.choice(ok, 9000)
        x = base[a].copy()
        g = np.arange(64)[None]
        sel = g >= pos[a][:, None]                              # the second half comes from the other character, moved to the cut of the first
        src = np.clip(g - pos[a][:, None] + pos[b][:, None], 0, 63)
        inside = (g - pos[a][:, None] + pos[b][:, None]) <= 63
        for i in range(len(x)):
            y = base[b[i]].take(src[i], axis=axis) * (inside[i][:, None] if axis == 0 else inside[i][None])
            if axis == 0:
                x[i][sel[i]] = y[sel[i]]
            else:
                x[i][:, sel[i]] = y[:, sel[i]]
        mix.append(x)
        print('axis', axis, 'characters with a clean cut', len(ok))
    mix = np.concatenate(mix)
    mix = mix[nearest(mix, t1) > 60]
    with get_context('spawn').Pool(6) as p:
        rnd = np.concatenate(p.map(strokes, range(100, 156)))
    I = np.concatenate([pics, im, mix, rnd]).astype('u1')
    kind = np.repeat([0, 1, 2, 3], [len(pics), len(im), len(mix), len(rnd)]).astype('u1')
    np.savez(OUT / 'pool.npz', images=I, kind=kind)
    print('images', len(I), np.bincount(kind), 'ink share by kind', [round(float((I[kind == k] >= 128).mean()), 3) for k in range(4)], f'| {time.time() - t0:.0f}s')
    show = np.concatenate([I[rng.choice(np.flatnonzero(kind == k), 12)] for k in range(4)]).reshape(4, 12, 64, 64)
    Image.fromarray(np.pad(show, ((0, 0), (0, 0), (2, 2), (2, 2)), constant_values=70).transpose(0, 2, 1, 3).reshape(4 * 68, 12 * 68)).resize((12 * 68 * 2, 4 * 68 * 2)).save(OUT / 'pool.png')
