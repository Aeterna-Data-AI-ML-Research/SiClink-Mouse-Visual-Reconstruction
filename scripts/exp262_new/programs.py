"""EXP262: seventeenth guess, asked the other way round: not "is the picture in the list" but "does a SAMPLE of the program look like the real shapes". 500 pictures per possible drawing program (random parts, layouts as often as estimated in layouts.py), then the sorts
their simulated responses fall into (shares.py) are compared with those of the real shapes. All programs put whole simple characters into the boxes of a layout; they differ in
  the drawing: font  hosts' font squeezed into the box; bold  the bold weight, so strokes stay about as wide; keep  hosts' font, proportions kept; skel  stroke skeletons (GlyphWiki) squeezed, strokes of one width
  the split:   half  two equal halves; nat  narrow left part, lower top part, as type designers do
  the parts:   s  characters of at most 4 strokes (220), m  at most 7 strokes (the 900 first of the table's low-stroke part)
No recording is read.      usage: programs.py dump.txt [procs]      -> /tmp/siclink260/poolpg.npz (2,748 training pictures first; code = program)"""
import sys, time
import pgenv
import numpy as np
from multiprocessing import get_context
from PIL import Image, ImageDraw, ImageFont
import gwiki
from fonts import HOST, DL, U
BOLD = DL + 'shs_bold/SourceHanSansSC-Bold.otf'; E = 1420
LAY = [('lr', .40), ('tb', .33), ('囗', .07), ('门', .04), ('冂', .02), ('厂', .04), ('广', .03), ('尸', .03), ('勹', .02), ('辶', .02)]
IN = {'囗': (.2, .2, .8, .82), '门': (.22, .3, .78, .95), '冂': (.2, .24, .8, .97), '厂': (.28, .22, 1, 1), '广': (.28, .3, 1, 1), '尸': (.28, .42, 1, 1), '勹': (.08, .36, .74, .95), '辶': (.36, 0, 1, .78)}
PROG = [(a, b, c) for a in ('font', 'bold', 'keep', 'skel') for b in ('half', 'nat') for c in 'sm']


def boxes(r, split):
    k = r.choice(len(LAY), p=[p for _, p in LAY]); n = LAY[k][0]
    if n == 'lr': s = .5 if split == 'half' else r.uniform(.3, .45); return None, [(0, 0, s - .04, 1), (s + .04, 0, 1, 1)]
    if n == 'tb': s = .5 if split == 'half' else r.uniform(.3, .6); return None, [(0, 0, 1, s - .04), (0, s + .04, 1, 1)]
    return n, [(0, 0, 1, 1), IN[n]]


def glyph(font, c):
    x, y, r, b = font.getbbox(c); t = Image.new('L', (r - x, b - y)); ImageDraw.Draw(t).text((-x, -y), c, font=font, fill=255); return t.crop(t.getbbox())


def work(a):
    p, seed, n, sets, sk = a
    draw, split, st = PROG[p]; r = np.random.default_rng([p, seed]); cs = sets[st]; o = []; fo = ImageFont.truetype(BOLD if draw == 'bold' else HOST, 1600); fh = ImageFont.truetype(HOST, 1600)
    while len(o) < n:
        fr, bx = boxes(r, split); ch = [fr or cs[r.integers(len(cs))], cs[r.integers(len(cs))]]
        if draw == 'skel':
            if any(c not in sk for c in ch): continue
            s = []
            for c, b in zip(ch, bx):
                q = np.concatenate([x[3] for x in sk[c]]); lo, hi = q.min(0).astype(float), q.max(0).astype(float); B0, B1 = np.array(b[:2]) * 180 + 10, np.array(b[2:]) * 180 + 10; f = (B1 - B0) / np.maximum(hi - lo, 1)
                thin = np.maximum(hi - lo, 1) < 25; f = np.where(thin, f[::-1].clip(0, 1), f); off = np.where(thin, (B0 + B1) / 2 - (lo + hi) / 2 * f, B0 - lo * f); s += [(t, h, e, x * f + off) for t, h, e, x in sk[c]]
            w = max(13.2 - .2 * (len(s) - 8), 6.); im = Image.new('L', (840, 840)); d = ImageDraw.Draw(im)
            for t, h, e, x in s: d.line([tuple(y) for y in (gwiki.path(t, h, e, x.astype(float), w) + 40) * 3], fill=255, width=max(int(round(w * 3)), 1), joint='curve')
            v = im.crop(im.getbbox()); f = E / 580; v = v.resize((max(1, round(v.width * f)), max(1, round(v.height * f))), Image.Resampling.LANCZOS)
        else:
            z = np.zeros((E, E), 'u1')
            for i, (c, b) in enumerate(zip(ch, bx)):
                t = glyph(fh if fr and i == 0 else fo, c); w, h = max(8, round((b[2] - b[0]) * E)), max(8, round((b[3] - b[1]) * E)); f = min(w / t.width, h / t.height)
                if draw == 'keep' or max(t.width / t.height, t.height / t.width) > 2.5: w2, h2 = max(8, round(t.width * f)), max(8, round(t.height * f))
                else: w2, h2 = w, h
                x0, y0 = round(b[0] * E) + (w - w2) // 2, round(b[1] * E) + (h - h2) // 2; q = np.asarray(t.resize((w2, h2), Image.Resampling.LANCZOS)); z[y0:y0 + h2, x0:x0 + w2] = np.maximum(z[y0:y0 + h2, x0:x0 + w2], q[:E - y0, :E - x0])
            v = Image.fromarray(z); v = v.crop(v.getbbox())
        if max(v.size) > 2000: continue
        q = Image.new('L', (2000, 2000)); q.paste(v, ((2000 - v.width) // 2, (2000 - v.height) // 2)); o.append(np.asarray(q.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS)))
    return p, np.stack(o)


if __name__ == '__main__':
    t0 = time.time(); cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines(); G = gwiki.load(sys.argv[1]); gwiki.G.update(G)
    low = cs[:220] + [c for c in cs[220:1100]]; sk = {}
    for c in low + [n for n, _ in LAY if len(n) == 1 and ord(n) > 255]:
        s = gwiki.strokes(G.get(f'u{ord(c):04x}-g', G.get(f'u{ord(c):04x}', '')))
        if s: sk[c] = s
    sets = {'s': cs[:220], 'm': low}; print(f'{len(sk)} skeletons | {time.time() - t0:.0f}s', flush=True)
    with get_context('spawn').Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool: r = pool.map(work, [(p, s, 100, sets, sk) for p in pgenv.progs(PROG) for s in pgenv.seeds(5)], chunksize=1)
    X, code = np.concatenate([x for _, x in r]), np.concatenate([np.full(len(x), p) for p, x in r]); tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
    np.savez(f'/tmp/siclink260/poolpg{pgenv.OUT}.npz', images=np.concatenate([tr, X]), code=np.r_[np.full(len(tr), -1), code])
    if not pgenv.OUT:
        for p, n in enumerate(PROG): print('  ', *n, 'ink', round(float((X[code == p] >= 128).mean()), 3))
    if pgenv.OUT: print(f'{len(X)} pictures | {time.time() - t0:.0f}s'); sys.exit()
    Image.fromarray(np.concatenate([np.concatenate(list(X[code == p][:22]), 1) for p in range(len(PROG))])).save('/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/programs.png'); print(f'{len(X)} pictures | {time.time() - t0:.0f}s')
