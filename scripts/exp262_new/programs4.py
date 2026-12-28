"""EXP262: fourth round: rules for the PROPORTIONS that a simple program could use with whole parts.
  stack  the two parts side by side (or one above the other) at their own size, ink box to ink box with a gap, then the whole pulled to a square: narrow parts stay narrow, a line stays a line
  box    each part pulled into the box that a piece of a real character of this layout has (type designer's proportions, whole parts)
  gw     GlyphWiki's own squeezed forms by position (as gwpairs.py), every part equally likely, few strokes
  line   a simple character over or under a full line, or between two
Drawings font / bold / skel as programs2.py. No recording is read.      usage: programs4.py dump.txt [procs]      -> /tmp/siclink260/poolpg4.npz"""
import sys, time, re, collections, zipfile
import pgenv
import numpy as np
from multiprocessing import get_context
from PIL import Image, ImageFont
import gwiki, programs2 as p2
from programs2 import HOST, BOLD, U, glyph, finish, skel, raster, SETS
from programs3 import cut, full, split, LAYS
PROG = [('stack', l, st, d) for l in ('lr', 'tb') for st in ('rad2-4', 'tab1-3', 'tab4') for d in ('font', 'bold', 'skel')]
PROG += [('box', l, st, d) for l in ('lr', 'tb', 'fr') for st in ('rad2-4', 'tab1-4') for d in ('font', 'skel')] + [('gw', l, 'few', 'skel') for l in ('lr', 'tb', 'in')] + [('line', 'tb', 'tab1-4', d) for d in ('font', 'skel')]


def work(a):
    p, seed, n, sets, sk, boxes, gw = a
    rule, lay, st, draw = PROG[p]; r = np.random.default_rng([55, p, seed]); o = []; fh = ImageFont.truetype(HOST, 1600); fo = ImageFont.truetype(BOLD, 1600) if draw == 'bold' else fh; E = 1420
    if rule == 'gw':
        gwiki.G.update(gw[lay][2])
        while len(o) < n:
            x, y = gw[lay][0][r.integers(len(gw[lay][0]))], gw[lay][1][r.integers(len(gw[lay][1]))]; gwiki.G['x'] = f'99:0:0:0:0:200:200:{x}$99:0:0:0:0:200:200:{y}'; s = gwiki.strokes(gwiki.G['x'])
            if not 3 <= len(s) <= 9: continue
            v = gwiki.one(('x', 13.2, .2, .94))
            if v is not None: o.append(np.frombuffer(v, 'u1').reshape(64, 64))
        return p, np.stack(o)
    cs = [c for c in sets[st] if c in sk]
    size = lambda c: glyph(fh, c).size
    while len(o) < n:
        ch = [cs[r.integers(len(cs))], cs[r.integers(len(cs))]]
        if rule == 'stack':
            (w1, h1), (w2, h2) = size(ch[0]), size(ch[1]); g = r.choice([40, 120])
            if lay == 'lr': t = w1 + g + w2; bx = [(0, 0, w1 / t, 1), ((w1 + g) / t, 0, 1, 1)]
            else: t = h1 + g + h2; bx = [(0, 0, 1, h1 / t), (0, (h1 + g) / t, 1, 1)]
        elif rule == 'line':
            k = r.integers(3); L = .06; bx, ch = ([(.06, 0, .94, .84), (0, .93, 1, 1.)], [ch[0], '一']) if k < 2 else ([(0, 0, 1, .07), (.06, .16, .94, 1.)], ['一', ch[0]])
        else:
            f, b0, b1 = boxes[lay][r.integers(len(boxes[lay]))]; bx = [b0, b1]
            if lay == 'fr':
                if f not in sk: continue
                ch = [f, ch[1]]
        if draw == 'skel': o.append(skel(ch, bx, sk, 13.2, E))
        else: o.append(raster(ch, bx, [fh if lay == 'fr' else fo, fo], E))
    return p, np.stack(o)


if __name__ == '__main__':
    t0 = time.time(); cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines(); G = gwiki.load(sys.argv[1]); gwiki.G.update(G); r = np.random.default_rng(0); f = ImageFont.truetype(HOST, 1600)
    use = collections.Counter()
    for n, d in G.items():
        if re.fullmatch(r'u[0-9a-f]{4,5}(-[gjtk]v?)?', n):
            for s in d.split('$'):
                q = s.split(':')
                if q[0] == '99' and len(q) > 7:
                    e = re.fullmatch(r'(u[0-9a-f]{4,5}-(\d\d))(-.*)?', q[7].split('@')[0])
                    if e and e[1] in G: use[(e[2], e[1])] += 1
    top = lambda k, lo: [b for (a, b), u in use.most_common() if a in k and u >= lo and len(gwiki.strokes(G[b])) <= 6]
    def closure(ns):
        o, q = {}, list(ns)
        while q:
            n = q.pop()
            if n in o or n not in G: continue
            o[n] = G[n]; q += [s.split(':')[7].split('@')[0] for s in G[n].split('$') if s.startswith('99:') and len(s.split(':')) > 7]
        return o
    gw = {k: (a, b, closure(a + b)) for k, a, b in (('lr', top(('01',), 3), top(('02',), 3)), ('tb', top(('03',), 3), top(('04',), 3)), ('in', top(('05',), 2), top(('06', '07'), 2)))}; print({k: (len(a), len(b)) for k, (a, b, c) in gw.items()})
    ids, st = {}, {}
    for l in open('/tmp/siclink262/dl_ids/ids.txt', encoding='utf8'):
        q = l.rstrip('\n').split('\t')
        if len(q) >= 3 and q[0].startswith('U+'): ids[q[1]] = q[2].split('[')[0]
    boxes = {}
    for lay, ops in LAYS.items():
        c_ = [c for c in cs[200:1700] if ids.get(c, 'x')[0] in ops]; r.shuffle(c_); o = []
        for c in c_[:220 if lay != 'fr' else 200]:
            x = cut(full(f, c), lay)
            if x is None: continue
            ys, xs = np.nonzero(np.maximum(*x) > 100); X0, Y0, W, H = xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1; b = []
            for y in x: v, u = np.nonzero(y > 100); b.append(((u.min() - X0) / W, (v.min() - Y0) / H, (u.max() + 1 - X0) / W, (v.max() + 1 - Y0) / H))
            o.append((split(ids[c])[0], *b))
        boxes[lay] = o
    print({k: len(v) for k, v in boxes.items()}, f'| {time.time() - t0:.0f}s', flush=True)
    sets = dict(SETS, **{'tab1-3': cs[:69], 'tab4': cs[69:200], 'tab1-4': cs[:200]}); sk = p2.skeletons(G, set(''.join(''.join(v) for v in sets.values())) | {b[0] for b in boxes['fr'] if len(b[0]) == 1} | {'一'})
    with get_context('spawn').Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool: R = pool.map(work, [(p, s, 125, sets, sk, boxes, gw if PROG[p][0] == 'gw' else None) for p in pgenv.progs(PROG) for s in pgenv.seeds(2)], chunksize=1)
    X, code = np.concatenate([x for _, x in R]), np.concatenate([np.full(len(x), p) for p, x in R]); tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
    np.savez(f'/tmp/siclink260/poolpg4{pgenv.OUT}.npz', images=np.concatenate([tr, X]), code=np.r_[np.full(len(tr), -1), code])
    if pgenv.OUT: print(f'{len(X)} pictures | {time.time() - t0:.0f}s'); sys.exit()
    Image.fromarray(np.concatenate([np.concatenate(list(X[code == p][:22]), 1) for p in range(len(PROG))])).save('/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/poolpg4.png'); print(f'{len(X)} pictures | {time.time() - t0:.0f}s')
