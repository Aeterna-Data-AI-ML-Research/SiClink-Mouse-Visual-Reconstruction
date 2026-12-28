"""EXP262: fourteenth guess about the new Task 4 shapes: a SIMPLE character put into a frame, under a roof, beside a radical, above or below a line, by a program that scales the hosts' font (no clean cut, many frames, families that share a part).
Second part: the 220 characters with the fewest strokes of the hosts' table. Two ways of scaling: the same weight of the font (strokes get thinner), the bold weight (strokes stay about as wide). Then the hosts' recipe. Pictures that equal a font character's are not removed.
No recording is read.      usage: structure.py [procs]     -> /tmp/siclink260/poolst.npz (2,748 training pictures first; code = 1000 * place in PARTS + 500 * bold + number of the second part)"""
import sys, time
import numpy as np
from multiprocessing import get_context
from PIL import Image, ImageDraw, ImageFont
from fonts import HOST, DL, U
BOLD = DL + 'shs_bold/SourceHanSansSC-Bold.otf'
# part, its box (x0 y0 x1 y1) and the box of the second part, in units of a 1500 x 1500 square
E = 1500
PARTS = [(c, (0, 0, 1, 1), b) for c, b in (('囗', (.2, .2, .8, .82)), ('门', (.22, .3, .78, .95)), ('冂', (.2, .24, .8, .97)), ('匚', (.2, .18, .95, .8)), ('凵', (.2, 0, .8, .8)), ('厂', (.28, .22, 1, 1)), ('广', (.28, .3, 1, 1)),
         ('尸', (.28, .42, 1, 1)), ('疒', (.38, .36, 1, 1)), ('辶', (.36, 0, 1, .78)), ('廴', (.38, 0, 1, .78)), ('勹', (.08, .36, .74, .95)), ('几', (.28, .2, .7, .8)), ('虍', (.28, .5, 1, 1)))]
PARTS += [('一', (0, .93, 1, 1.), (.08, 0, .92, .82)), ('一', (0, 0, 1, .07), (.08, .17, .92, 1.))]
PARTS += [(c, (0, 0, .33, 1), (.4, 0, 1, 1)) for c in '亻氵扌口讠木土月目石山虫女日火王']
PARTS += [(c, (.05, 0, .95, .3), (.05, .38, .95, 1)) for c in '艹宀⺮人穴山口日田']
PARTS += [(c, (0, .62, 1, 1), (.08, 0, .92, .55)) for c in '口日土木心皿山女']
KEEP = '口土月目石山虫女日火王木'


def glyph(font, c):
    x, y, r, b = font.getbbox(c)
    if r <= x or b <= y:
        return None
    t = Image.new('L', (r - x, b - y)); ImageDraw.Draw(t).text((-x, -y), c, font=font, fill=255)
    k = t.getbbox()
    return t.crop(k) if k else None


def fit(t, box, stretch):
    """picture t into the box; thin ones (a line, a hook) keep their form"""
    w, h = max(8, round((box[2] - box[0]) * E)), max(8, round((box[3] - box[1]) * E))
    a = min(w / t.width, h / t.height)
    if not stretch or max(t.width / t.height, t.height / t.width) > 2.2:
        t = t.resize((max(8, round(t.width * a)), max(8, round(t.height * a))), Image.Resampling.LANCZOS)
    else:
        t = t.resize((w, h), Image.Resampling.LANCZOS)
    return t, (round(box[0] * E) + (w - t.width) // 2, round(box[1] * E) + (h - t.height) // 2)


def make(job):
    k, cs = job
    c, b0, b1 = PARTS[k]
    out, code = [], []
    for bold in (0, 1):
        fo, fb = ImageFont.truetype(HOST, 1600), ImageFont.truetype(BOLD if bold else HOST, 1600)
        whole = b0 == (0, 0, 1, 1) or c == '一'
        p = glyph(fo if whole else fb, c)
        if p is None: continue
        for i, x in enumerate(cs):
            g = glyph(fb, x)
            if g is None: continue
            v = Image.new('L', (E, E))
            for t, box in ((p, b0), (g, b1)):
                if c == '一' and box == b0:
                    t = t.resize((E, max(8, round(t.height * E / t.width))), Image.Resampling.LANCZOS); at = (0, round(b0[1] * E))
                else:
                    t, at = fit(t, box, True)
                lay = Image.new('L', (E, E)); lay.paste(t, at)
                v = Image.fromarray(np.maximum(np.asarray(v), np.asarray(lay)))
            v = v.crop(v.getbbox())
            q = Image.new('L', (2000, 2000)); q.paste(v, ((2000 - v.width) // 2, (2000 - v.height) // 2))
            out.append(np.asarray(q.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS))); code.append(1000 * k + 500 * bold + i)
    return np.stack(out), np.array(code)


if __name__ == '__main__':
    t0 = time.time()
    cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:220]
    with get_context('spawn').Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as pool:
        r = pool.map(make, [(k, cs) for k in range(len(PARTS))], chunksize=1)
    X, code = np.concatenate([a for a, _ in r]), np.concatenate([b for _, b in r])
    tr = np.load('/tmp/siclink262/up_e/train2748.npz'); tr = tr[tr.files[0]]
    np.savez('/tmp/siclink260/poolst.npz', images=np.concatenate([tr, X]), code=np.r_[np.full(len(tr), -1), code])
    rng = np.random.default_rng(1)
    rows = []
    for bold in (0, 1):
        for a in range(0, len(PARTS), 25):
            rows.append(np.concatenate([X[rng.choice(np.flatnonzero((code // 1000 == k) & (code % 1000 // 500 == bold)))] if k < len(PARTS) else np.zeros((64, 64), 'u1') for k in range(a, a + 25)], 1))
    Image.fromarray(np.concatenate(rows)).save('/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/structure.png')
    print(f'{len(X)} pictures, ink {np.mean(X >= 128):.3f}; thin / wide strokes {np.mean(X[code % 1000 < 500] >= 128):.3f} / {np.mean(X[code % 1000 >= 500] >= 128):.3f}; hosts\' same characters {np.mean(tr[:200] >= 128):.3f} | {time.time() - t0:.0f} s')
