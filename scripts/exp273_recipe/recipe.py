"""EXP273: the recipe build for Task 4. Hypothesis from EXP265 and the sheets of Dec 29: a good share of the new shapes are a FRAME (囗 门 广 厂 尸 匚 辶 ...) or a FULL LINE around ONE WHOLE SIMPLE
CHARACTER, drawn font-like. Earlier sets of this sort were fixed lists; here every picture carries its PARAMETERS, so that the proportions can be learned from all 300 shapes of both mice at once.

Geometry comes from DONORS: real characters of the hosts' font with that frame (or with a line above / below). A donor gives the size of the glyph, the box of the frame and the box of the inside.
A picture = frame (the frame's own glyph pulled into the donor's frame box, or the donor's cut frame piece) + one simple character put into the donor's inside box, with free parameters:
  s     size of the inside relative to the donor's inside box (.6 to 1.15)        keep  1 = proportions of the character kept, 0 = pulled to the box
  wt    0 light, 1 regular, 2 bold font for the inside                            fsrc  0 = frame glyph, 1 = donor's own frame piece
Public font and the public structure table (CJKVI) only; no recording is read here.
usage: recipe.py make name [nfr=6000] [nln=2400] [seed=0] [procs=3] [inner=400] [fix=key:value,...]   -> /tmp/siclink260/pool<name>.npz
       images (the 2,748 training pictures first, as every pool), code (-1 training, 0 frame, 1 line), par [n, 12] = family index, donor code (made-up donors: private-use codes), inner code, s, keep, wt, fsrc, glyph height / width, inside box x0 y0 x1 y1; fam = names
       recipe.py grid name [sets=s:keep:wt:fsrc,...] [lsets= the same for the line families] [nd=3 donors per family] [fams=] [inner=400]      the full set at chosen settings
       recipe.py sheet name out.png [n=40]"""
import sys, time, collections
import numpy as np
from pathlib import Path
from PIL import Image, ImageFont
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp262_new'))
from fonts import HOST, DL, U                                             # noqa: E402
from programs2 import glyph, finish, KX                                    # noqa: E402
from programs3 import cut, full, split                                     # noqa: E402
FONTS = [DL + 'shs_light/SourceHanSansSC-Light.otf', HOST, DL + 'shs_bold/SourceHanSansSC-Bold.otf']
FRAMES = '囗门冂凵匚厂广疒尸户勹几辶廴'                                # frames whose own glyph is the frame alone (气 风 走 是 毛 虍 carry an inside of their own)
D = '/tmp/siclink260/'


def tables():
    ids = {}
    for l in open('/tmp/siclink262/dl_ids/ids.txt', encoding='utf8'):
        q = l.rstrip('\n').split('\t')
        if len(q) >= 3 and q[0].startswith('U+'): ids[q[1]] = q[2].split('[')[0]
    cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()
    font = [chr(c) for c in np.load('/tmp/siclink262/base_codes.npz')['code'] if c]
    return ids, cs, font


def donors(seed=0, per=40):
    """per family: (name, kind, [(donor, W, H, frame box, inside box, frame piece)]); boxes in shares of the donor's ink box, sizes in pixels at font size 1600.
    Frames: the frame's own glyph, pulled to the donor's ink box, is the template; a whole stroke (connected piece) of the donor that lies mostly on it is frame, the rest is the inside;
    a donor whose frame does not come off whole (inside fused to it) is not used. Lines: real characters with a line above / below, and made-up donors (a full line, gap and margins drawn at random)."""
    from scipy import ndimage as nd
    ids, cs, font = tables(); r = np.random.default_rng(seed); fh = ImageFont.truetype(HOST, 1600); fam = collections.defaultdict(list)
    for c in font:
        s = ids.get(c, '')
        if s and s[0] in '⿴⿵⿶⿷⿸⿹⿺':
            p = split(s)
            if len(p) == 2 and p[0] in FRAMES: fam[('fr', p[0])].append(c)
        elif len(s) == 3 and s[0] == '⿱' and '一' in s[1:] and s != '⿱一一': fam[('ln', 'below' if s[2] == '一' else 'above')].append(c)
    out = []
    for (kind, name), cc in sorted(fam.items(), key=lambda kv: (kv[0][0], FRAMES.find(kv[0][1]), kv[0][1])):
        cc = list(cc); r.shuffle(cc); o = []
        for c in cc:
            if len(o) >= per: break
            x = full(fh, c); bb = x > 100; ys, xs = np.nonzero(bb); X0, Y0, W, H = xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1
            if kind == 'fr':
                G = np.zeros_like(bb); G[Y0:Y0 + H, X0:X0 + W] = np.asarray(glyph(fh, name).resize((int(W), int(H)), Image.Resampling.LANCZOS)) > 100
                Gd = nd.binary_dilation(G, iterations=int(.05 * max(W, H))); lab, n = nd.label(bb); fr = np.zeros_like(bb)
                for i in range(1, n + 1):
                    q = lab == i
                    if (q & Gd).sum() >= .6 * q.sum(): fr |= q
                if not fr.any() or (G & nd.binary_dilation(fr, iterations=int(.05 * max(W, H)))).sum() < .75 * G.sum() or (fr & ~Gd).sum() > .12 * fr.sum() or (bb & ~fr).sum() < 800: continue
                A, B = np.where(fr, x, 0).astype('u1'), np.where(fr, 0, x).astype('u1')
            else:
                pc = cut(x, 'tb')
                if pc is None: continue
                A, B = pc if name == 'above' else pc[::-1]                  # A = the line, B = the character
            b = []
            for y in (A, B): v, u = np.nonzero(y > 100); b.append(((u.min() - X0) / W, (v.min() - Y0) / H, (u.max() + 1 - X0) / W, (v.max() + 1 - Y0) / H))
            if kind == 'ln' and (b[0][3] - b[0][1] > .2 or b[0][2] - b[0][0] < .7): continue      # the line piece must be one flat full stroke
            if kind == 'fr' and (b[1][2] - b[1][0] < .3 or b[1][3] - b[1][1] < .3): continue       # an inside too small to hold a character
            o.append((c, 2 * int(W), 2 * int(H), b[0], b[1], A[Y0:Y0 + H, X0:X0 + W].copy()))
        if kind == 'ln':                                                    # made-up donors: the font's own line at full width, the character in the rest
            t = np.asarray(glyph(fh, '一').resize((740, 54), Image.Resampling.LANCZOS))
            for j in range(per - len(o)):
                Hh, g, mx = int(r.integers(600, 760)), r.uniform(.03, .2), r.uniform(0, .2); A = np.zeros((Hh, 740), 'u1'); tl = 54 / Hh
                if name == 'below': A[Hh - 54:] = t; bl, bc = (0, 1 - tl, 1, 1), (mx, 0, 1 - mx, 1 - tl - g)
                else: A[:54] = t; bl, bc = (0, 0, 1, tl), (mx, tl + g, 1 - mx, 1)
                o.append((chr(0xE000 + j), 1480, 2 * Hh, bl, bc, A))
        if len(o) >= 3: out.append((name, kind, o))
    return out


def compose(f, d, ci, s, keep, wt, fsrc, fonts):
    c, W, H, b0, b1, A = d; z = np.zeros((H, W), 'u1')
    if fsrc: z = np.asarray(Image.fromarray(A).resize((W, H), Image.Resampling.LANCZOS)).copy()
    else:
        t = glyph(fonts[1], f); w, h = max(8, round((b0[2] - b0[0]) * W)), max(8, round((b0[3] - b0[1]) * H)); x0, y0 = round(b0[0] * W), round(b0[1] * H)
        q = np.asarray(t.resize((w, h), Image.Resampling.LANCZOS)); z[y0:y0 + h, x0:x0 + w] = q[:H - y0, :W - x0]
    t = glyph(fonts[wt], ci); cx, cy, bw, bh = (b1[0] + b1[2]) / 2 * W, (b1[1] + b1[3]) / 2 * H, (b1[2] - b1[0]) * W * s, (b1[3] - b1[1]) * H * s
    if keep or max(t.width / t.height, t.height / t.width) > 2.5: g = min(bw / t.width, bh / t.height); w, h = max(8, round(t.width * g)), max(8, round(t.height * g))
    else: w, h = max(8, round(bw)), max(8, round(bh))
    x0, y0 = max(0, round(cx - w / 2)), max(0, round(cy - h / 2)); q = np.asarray(t.resize((w, h), Image.Resampling.LANCZOS))[:H - y0, :W - x0]
    z[y0:y0 + q.shape[0], x0:x0 + q.shape[1]] = np.maximum(z[y0:y0 + q.shape[0], x0:x0 + q.shape[1]], q)
    v = Image.fromarray(z); return finish(v.crop(v.getbbox()))


def work(a):
    seed, n, fams, DN, inner, fix = a; r = np.random.default_rng([273, seed]); fonts = [ImageFont.truetype(p, 1600) for p in FONTS]; X, P = [], []
    while len(X) < n:
        k = fams[r.integers(len(fams))]; name, kind, dd = DN[k]; d = dd[r.integers(len(dd))]; ci = inner[r.integers(len(inner))]
        s, keep, wt, fsrc = r.uniform(.6, 1.15), int(r.integers(2)), int(r.choice(3, p=[.25, .5, .25])), int(r.integers(2))
        s, keep, wt, fsrc = fix.get('s', s), int(fix.get('keep', keep)), int(fix.get('wt', wt)), int(fix.get('fsrc', fsrc))
        X.append(compose(name if kind == 'fr' else '一', d, ci, s, keep, wt, fsrc, fonts)); P.append((k, ord(d[0]), ord(ci), s, keep, wt, fsrc, d[2] / d[1], *d[4]))
    return np.stack(X), np.array(P, 'f8')


def gridwork(a):
    """every inner character in one family, for the given donors and settings"""
    k, di, inner, sets, DN = a; fonts = [ImageFont.truetype(p, 1600) for p in FONTS]; name, kind, dd = DN[k]; X, P = [], []
    for j in di:
        d = dd[j]
        for (s, keep, wt, fsrc) in sets:
            for ci in inner: X.append(compose(name if kind == 'fr' else '一', d, ci, s, keep, wt, fsrc, fonts)); P.append((k, ord(d[0]), ord(ci), s, keep, wt, fsrc, d[2] / d[1], *d[4]))
    return np.stack(X), np.array(P, 'f8')


def inner_list(cs, n):
    o = list(dict.fromkeys(cs[:n] + list(KX[2] + KX[3] + KX[4]))); fh = ImageFont.truetype(HOST, 200)
    return [c for c in o if fh.getmask(c).getbbox()]


if __name__ == '__main__':
    t0, mode, name = time.time(), sys.argv[1], sys.argv[2]
    if mode == 'make':
        from multiprocessing import get_context
        arg = dict(nfr='6000', nln='2400', seed='0', procs='3', inner='400', fix=''); arg.update(q.split('=') for q in sys.argv[3:])
        fix = {k: float(v) for k, v in (q.split(':') for q in arg['fix'].split(',') if q)}
        DN = donors(); _, cs, _ = tables(); inner = inner_list(cs, int(arg['inner'])); fr = [i for i, d in enumerate(DN) if d[1] == 'fr']; ln = [i for i, d in enumerate(DN) if d[1] == 'ln']
        print('families (donors): ' + ' '.join(f'{d[0]}:{len(d[2])}' for d in DN) + f' | {len(inner)} inner characters | {time.time() - t0:.0f}s', flush=True)
        jobs = [(int(arg['seed']) * 1000 + j, 200, fr, DN, inner, fix) for j in range(int(arg['nfr']) // 200)] + [(int(arg['seed']) * 1000 + 500 + j, 200, ln, DN, inner, fix) for j in range(int(arg['nln']) // 200)]
        with get_context('spawn').Pool(int(arg['procs'])) as pool: res = pool.map(work, jobs, chunksize=1)
        X, P = np.concatenate([x for x, _ in res]), np.concatenate([p for _, p in res]); tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
        kind = np.array([0 if DN[int(k)][1] == 'fr' else 1 for k in P[:, 0]])
        np.savez(D + f'pool{name}.npz', images=np.concatenate([tr, X]), code=np.r_[np.full(len(tr), -1), kind], par=P, fam=np.array([d[0] for d in DN]), inner=np.array(inner))
        print(f'pool{name}: {len(X)} pictures ({int((kind == 0).sum())} frames, {int((kind == 1).sum())} lines) | {time.time() - t0:.0f}s')
    elif mode == 'grid':                                                  # the full set: every inner character x chosen donors x chosen settings, per family
        from multiprocessing import get_context
        arg = dict(sets='.9:0:1:0', lsets='', nd='3', procs='3', inner='400', fams='', seed='1'); arg.update(q.split('=') for q in sys.argv[3:])
        rd = lambda v: [(float(a), int(b), int(c), int(d)) for a, b, c, d in (q.split(':') for q in v.split(','))]; sets = rd(arg['sets']); lsets = rd(arg['lsets'] or arg['sets']); DN = donors(); _, cs, _ = tables(); inner = inner_list(cs, int(arg['inner']))
        use = [i for i, d in enumerate(DN) if not arg['fams'] or d[0] in arg['fams'].split(',')]; r = np.random.default_rng(int(arg['seed'])); jobs = []
        for k in use:
            for j in r.choice(len(DN[k][2]), min(int(arg['nd']), len(DN[k][2])), replace=False): jobs.append((k, [int(j)], inner, sets if DN[k][1] == 'fr' else lsets, DN))
        with get_context('spawn').Pool(int(arg['procs'])) as pool: res = pool.map(gridwork, jobs, chunksize=1)
        X, P = np.concatenate([x for x, _ in res]), np.concatenate([p for _, p in res]); tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
        kind = np.array([0 if DN[int(k)][1] == 'fr' else 1 for k in P[:, 0]])
        np.savez(D + f'pool{name}.npz', images=np.concatenate([tr, X]), code=np.r_[np.full(len(tr), -1), kind], par=P, fam=np.array([d[0] for d in DN]), inner=np.array(inner))
        print(f'pool{name}: {len(X)} pictures ({len(jobs)} donors, settings frames {sets} lines {lsets}, {len(inner)} inner characters) | {time.time() - t0:.0f}s')
    else:
        z = np.load(D + f'pool{name}.npz'); n = int(dict(q.split('=') for q in sys.argv[4:]).get('n', 40)); X, P = z['images'][2748:], z['par']; r = np.random.default_rng(0); rows = []
        for k in np.unique(P[:, 0]): j = np.flatnonzero(P[:, 0] == k); rows.append(np.concatenate(list(X[r.choice(j, n, replace=len(j) < n)]), 1))
        Image.fromarray(np.concatenate(rows)).save(sys.argv[3]); print(sys.argv[3], [str(x) for x in z['fam']])
