"""EXP262: fifth round: kinds of made-up shapes no earlier round had: three parts, nested parts, frames with two parts, doubled parts, parts laid over each other, mirrored / turned characters, one mirrored part, loose strokes laid on a grid.
Whole simple parts (tab1-4 = the 200 simplest characters, rad2-4 = Kangxi radicals), hosts' font or one stroke width. No recording is read.      usage: programs5.py dump.txt [procs]      -> /tmp/siclink260/poolpg5.npz"""
import sys, time
import numpy as np
from multiprocessing import get_context
from PIL import Image, ImageDraw, ImageFont
import programs2 as p2
from programs2 import HOST, FR, FP, IN, glyph, finish, skel, raster, boxes
PROG = [(k, d) for k in ('lr3', 'tb3', 'l-tb', 'tb-r', 't-lr', 'lr-b', 'pin', 'fr-lr', 'fr-tb', 'dup-lr', 'dup-tb', 'over') for d in ('font', 'skel')]
PROG += [(k, 'font') for k in ('flip-lr', 'flip-ud', 'turn90', 'turn180', 'part-flip-lr', 'part-flip-tb', 'part-turn-lr', 'part-turn-tb')] + [('grid', 'skel'), ('grid4', 'skel'), ('few', 'skel')]


def work(a):
    p, seed, n, sets, sk = a
    k, d = PROG[p]; r = np.random.default_rng([99, p, seed]); o = []; fh = ImageFont.truetype(HOST, 1600); E = 1420; few = [c for c in sets['simple'] if c in sk]; mid = sets['mid']
    while len(o) < n:
        if k in ('flip-lr', 'flip-ud', 'turn90', 'turn180'):
            t = glyph(fh, mid[r.integers(len(mid))]); t = t.transpose({'flip-lr': 0, 'flip-ud': 1, 'turn90': 2, 'turn180': 3}[k]); o.append(finish(t.resize((max(8, t.width * E // 1600), max(8, t.height * E // 1600))))); continue
        if k.startswith('grid') or k == 'few':                           # loose strokes: lying, standing, falling left, falling right, dot, on a grid of 4 x 4 or free
            m = r.integers(4, 9); im = Image.new('L', (840, 840)); q = ImageDraw.Draw(im); g = {'grid': 5, 'grid4': 4, 'few': 0}[k]
            for _ in range(m):
                u = r.integers(5); L = r.uniform(.3, 1.); x, y = r.uniform(0, 1 - L * (u != 1) * .99), r.uniform(0, 1 - L * (u != 0) * .99)
                if g: L = r.integers(2, g) / (g - 1); x, y = r.integers(0, g) / (g - 1), r.integers(0, g) / (g - 1); x, y = min(x, 1 - L * (u != 1)), min(y, 1 - L * (u != 0))
                a_ = {0: (x, y, x + L, y), 1: (x, y, x, y + L), 2: (x + L * .7, y, x, y + L), 3: (x, y, x + L * .8, y + L), 4: (x, y, x + .14, y + .16)}[int(u)]; q.line([(120 + 600 * a_[0], 120 + 600 * a_[1]), (120 + 600 * a_[2], 120 + 600 * a_[3])], fill=255, width=40)
            v = im.crop(im.getbbox()); f = E / 640; o.append(finish(v.resize((max(1, round(v.width * f)), max(1, round(v.height * f))), Image.Resampling.LANCZOS))); continue
        ch = [few[i] for i in r.integers(len(few), size=3)]; s, u = r.uniform(.33, .45), r.uniform(.38, .55); g = .03
        if k == 'lr3': bx = [(0, 0, .3, 1), (.36, 0, .64, 1), (.7, 0, 1, 1)]
        elif k == 'tb3': bx = [(0, 0, 1, .3), (0, .36, 1, .64), (0, .7, 1, 1)]
        elif k == 'l-tb': bx = [(0, 0, s - g, 1), (s + g, 0, 1, u - g), (s + g, u + g, 1, 1)]
        elif k == 'tb-r': bx = [(0, 0, 1 - s - g, u - g), (0, u + g, 1 - s - g, 1), (1 - s + g, 0, 1, 1)]
        elif k == 't-lr': bx = [(0, 0, 1, s - g), (0, s + g, .47, 1), (.53, s + g, 1, 1)]
        elif k == 'lr-b': bx = [(0, 0, .47, 1 - s - g), (.53, 0, 1, 1 - s - g), (0, 1 - s + g, 1, 1)]
        elif k == 'pin': bx = [(.2, 0, .8, .47), (0, .53, .47, 1), (.53, .53, 1, 1)]; ch = [ch[0]] * 3
        elif k in ('fr-lr', 'fr-tb'):
            f = FR[r.choice(len(FR), p=FP)]; x0, y0, x1, y1 = IN[f]; xm, ym = (x0 + x1) / 2, (y0 + y1) / 2; ch = [f, ch[1], ch[2]]; bx = [(0, 0, 1, 1)] + ([(x0, y0, xm - .02, y1), (xm + .02, y0, x1, y1)] if k == 'fr-lr' else [(x0, y0, x1, ym - .02), (x0, ym + .02, x1, y1)])
        elif k == 'over': ch = ch[:2]; bx = [(0, 0, 1, 1), (.0, .0, 1, 1)]
        else:
            _, bx = boxes(r, k[-2:], 'half' if k.startswith('dup') else 'nat', .04); ch = [ch[0]] * 2 if k.startswith('dup') else ch[:2]
        if k.startswith('part'):
            z = np.zeros((E, E), 'u1'); w_ = r.integers(2)
            for i, (c, b) in enumerate(zip(ch, bx)):
                t = glyph(fh, c); t = (t.transpose(0 if 'flip' in k else 3) if i == w_ else t); w, h = round((b[2] - b[0]) * E), round((b[3] - b[1]) * E); f = min(w / t.width, h / t.height); w2, h2 = (max(8, round(t.width * f)), max(8, round(t.height * f))) if max(t.width / t.height, t.height / t.width) > 2.5 else (w, h)
                x0, y0 = round(b[0] * E) + (w - w2) // 2, round(b[1] * E) + (h - h2) // 2; q = np.asarray(t.resize((w2, h2), Image.Resampling.LANCZOS)); z[y0:y0 + h2, x0:x0 + w2] = np.maximum(z[y0:y0 + h2, x0:x0 + w2], q[:E - y0, :E - x0])
            v = Image.fromarray(z); o.append(finish(v.crop(v.getbbox()))); continue
        o.append(skel(ch, bx, sk, 13.2, E) if d == 'skel' else raster(ch, bx, [fh] * len(ch), E))
    return p, np.stack(o)


if __name__ == '__main__':
    cs = open(p2.U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()
    p2.run(PROG, work, 'poolpg5', sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4, extra={'simple': cs[:140], 'mid': cs[100:900]})
