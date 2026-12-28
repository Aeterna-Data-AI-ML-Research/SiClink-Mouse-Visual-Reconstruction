"""EXP262: seventeenth guess, second round (programs.py, mixdiag.py): layouts apart (beside, above, frame), other lists of parts (Kangxi radicals), split, gap, stroke width. 250 pictures per program. No recording is read.
A program = (draw, layout, parts, split, gap, width of the strokes, place size).      usage: programs2.py dump.txt [procs]      -> /tmp/siclink260/poolpg2.npz"""
import sys, time
import pgenv
import numpy as np
from multiprocessing import get_context
from PIL import Image, ImageDraw, ImageFont
import gwiki
from fonts import HOST, DL, U
BOLD = DL + 'shs_bold/SourceHanSansSC-Bold.otf'
IN = {'囗': (.2, .2, .8, .82), '门': (.22, .3, .78, .95), '冂': (.2, .24, .8, .97), '厂': (.28, .22, 1, 1), '广': (.28, .3, 1, 1), '尸': (.28, .42, 1, 1), '勹': (.08, .36, .74, .95), '匚': (.2, .18, .95, .8)}
FR = list(IN); FP = np.array([7, 4, 2, 4, 3, 3, 2, 1.]); FP /= FP.sum()
# Kangxi radicals by strokes, forms of the hosts' font; 门 车 贝 见 also in the mainland form
KX = {1: '一丨丶丿乙亅', 2: '二亠人儿入八冂冖冫几凵刀力勹匕匚匸十卜卩厂厶又', 3: '口囗土士夂夊夕大女子宀寸小尢尸屮山巛工己巾干幺广廴廾弋弓彐彡彳门马',
      4: '心戈户手支攴文斗斤方无日曰月木欠止歹殳毋比毛氏气水火爪父爻爿片牙牛犬车贝见韦风', 5: '玄玉瓜瓦甘生用田疋疒癶白皮皿目矛矢石示禸禾穴立鸟龙', 6: '竹米糸缶网羊羽老而耒耳聿肉臣自至臼舌舛舟艮色艸虍虫血行衣襾页齐', 7: '見角言谷豆豕豸貝赤走足身車辛辰辵邑酉釆里'}
SETS = {'rad1-3': KX[1] + KX[2] + KX[3], 'rad2-4': KX[2] + KX[3] + KX[4], 'rad3-5': KX[3] + KX[4] + KX[5], 'rad5-7': KX[5] + KX[6] + KX[7]}
PROG = [('skel', l, p, 'nat', .04, 13.2, 1420) for l in ('lr', 'tb', 'fr') for p in ('rad1-3', 'rad2-4', 'rad3-5', 'rad5-7', 'tab1-3', 'tab4', 'tab5')]
PROG += [('skel', l, 'tab4', s, g, w, z) for l in ('lr', 'tb') for s, g, w, z in (('half', .04, 13.2, 1420), ('nat', .0, 13.2, 1420), ('nat', .08, 13.2, 1420), ('nat', .04, 11., 1420), ('nat', .04, 15.5, 1420), ('nat', .04, 13.2, 1280))]
PROG += [(d, l, 'tab4', 'nat', .04, 0, 1420) for l in ('lr', 'tb', 'fr') for d in ('font', 'bold')]


def boxes(r, lay, split, gap):
    if lay == 'fr': n = FR[r.choice(len(FR), p=FP)]; return n, [(0, 0, 1, 1), IN[n]]
    s = .5 if split == 'half' else r.uniform(.3, .45) if lay == 'lr' else r.uniform(.35, .6)
    return None, ([(0, 0, s - gap, 1), (s + gap, 0, 1, 1)] if lay == 'lr' else [(0, 0, 1, s - gap), (0, s + gap, 1, 1)])


def glyph(font, c):
    x, y, r, b = font.getbbox(c); t = Image.new('L', (r - x, b - y)); ImageDraw.Draw(t).text((-x, -y), c, font=font, fill=255); return t.crop(t.getbbox())


def finish(v):
    q = Image.new('L', (2000, 2000)); q.paste(v, ((2000 - v.width) // 2, (2000 - v.height) // 2)); return np.asarray(q.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS))


def skel(ch, bx, sk, w0, E):
    """characters ch in the boxes bx (0..1), strokes of one width; E size of the whole in the 2000 square"""
    s = []
    for c, b in zip(ch, bx):
        q = np.concatenate([x[3] for x in sk[c]]); lo, hi = q.min(0).astype(float), q.max(0).astype(float); B0, B1 = np.array(b[:2]) * 180 + 10, np.array(b[2:]) * 180 + 10; f = (B1 - B0) / np.maximum(hi - lo, 1)
        thin = np.maximum(hi - lo, 1) < 25; f = np.where(thin, f[::-1].clip(0, 1), f); off = np.where(thin, (B0 + B1) / 2 - (lo + hi) / 2 * f, B0 - lo * f); s += [(t, h, e, x * f + off) for t, h, e, x in sk[c]]
    w = max(w0 - .2 * (len(s) - 8), 6.); im = Image.new('L', (840, 840)); d = ImageDraw.Draw(im)
    for t, h, e, x in s: d.line([tuple(y) for y in (gwiki.path(t, h, e, x.astype(float), w) + 40) * 3], fill=255, width=max(int(round(w * 3)), 1), joint='curve')
    v = im.crop(im.getbbox()); f = E / 580; return finish(v.resize((max(1, round(v.width * f)), max(1, round(v.height * f))), Image.Resampling.LANCZOS))


def raster(ch, bx, fonts, E):
    z = np.zeros((E, E), 'u1')
    for c, b, fo in zip(ch, bx, fonts):
        t = glyph(fo, c); w, h = max(8, round((b[2] - b[0]) * E)), max(8, round((b[3] - b[1]) * E)); f = min(w / t.width, h / t.height)
        w2, h2 = (max(8, round(t.width * f)), max(8, round(t.height * f))) if max(t.width / t.height, t.height / t.width) > 2.5 else (w, h)
        x0, y0 = round(b[0] * E) + (w - w2) // 2, round(b[1] * E) + (h - h2) // 2; q = np.asarray(t.resize((w2, h2), Image.Resampling.LANCZOS)); z[y0:y0 + h2, x0:x0 + w2] = np.maximum(z[y0:y0 + h2, x0:x0 + w2], q[:E - y0, :E - x0])
    v = Image.fromarray(z); return finish(v.crop(v.getbbox()))


def work(a):
    p, seed, n, sets, sk = a
    draw, lay, st, split, gap, w0, E = PROG[p]; r = np.random.default_rng([77, p, seed]); cs = [c for c in sets[st] if c in sk]; o = []; fo = ImageFont.truetype(BOLD if draw == 'bold' else HOST, 1600); fh = ImageFont.truetype(HOST, 1600)
    while len(o) < n:
        fr, bx = boxes(r, lay, split, gap); ch = [fr or cs[r.integers(len(cs))], cs[r.integers(len(cs))]]
        o.append(skel(ch, bx, sk, w0, E) if draw == 'skel' else raster(ch, bx, [fh if fr else fo, fo], E))
    return p, np.stack(o)


def skeletons(G, chars):
    sk = {}
    for c in chars:
        s = gwiki.strokes(G.get(f'u{ord(c):04x}-g', G.get(f'u{ord(c):04x}', '')))
        if s: sk[c] = s
    return sk


def run(PROG, work, out, dump, procs, extra={}):
    t0 = time.time(); cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines(); G = gwiki.load(dump); gwiki.G.update(G)
    sets = dict(SETS, **{'tab1-3': cs[:69], 'tab4': cs[69:200], 'tab5': cs[220:400]}, **extra); sk = skeletons(G, set(''.join(''.join(v) for v in sets.values())) | set(FR)); print(f'{len(sk)} skeletons | {time.time() - t0:.0f}s', flush=True)
    with get_context('spawn').Pool(procs) as pool: r = pool.map(work, [(p, s, 125, sets, sk) for p in pgenv.progs(PROG) for s in pgenv.seeds(2)], chunksize=1)
    X, code = np.concatenate([x for _, x in r]), np.concatenate([np.full(len(x), p) for p, x in r]); tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
    np.savez(f'/tmp/siclink260/{out}{pgenv.OUT}.npz', images=np.concatenate([tr, X]), code=np.r_[np.full(len(tr), -1), code])
    if pgenv.OUT: print(f'{len(X)} pictures | {time.time() - t0:.0f}s'); sys.exit()
    Image.fromarray(np.concatenate([np.concatenate(list(X[code == p][:22]), 1) for p in range(len(PROG))])).save(f'/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/{out}.png'); print(f'{len(X)} pictures, {len(PROG)} programs | {time.time() - t0:.0f}s')


if __name__ == '__main__': run(PROG, work, 'poolpg2', sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
