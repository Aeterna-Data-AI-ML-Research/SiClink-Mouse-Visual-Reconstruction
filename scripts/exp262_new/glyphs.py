"""EXP262: the glyphs of the hosts' font that no character code reaches. Source Han Sans SC 2.005 has 65,535 glyphs, 44,345 behind a character code; the other 21,190 are mostly the Japanese, Korean,
Taiwan and Hong Kong forms of Chinese characters, which differ from the mainland form "by only a few local strokes" (the hosts' words about their glyphs), and 2,735 that no feature reaches.
None of them was ever in a practice set, because a character code always draws the mainland form. Drawn here from the outlines, then exactly as the hosts draw a character
(ink box cut out, centred on 2000 x 2000, reduced to 500, then to 64). No recording is read.
usage: glyphs.py check          a few training characters through this route against the hosts' pictures
       glyphs.py all [procs]    all glyphs without a code -> /tmp/siclink262/glyphs.npz and the upload file hv_2.npz"""
import sys
import time
import collections
import numpy as np
from multiprocessing import get_context
from PIL import Image, ImageChops, ImageDraw
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
F = '/Volumes/pics/kaggle/SiClink/Untitled/.cache_tmp/bowen_calibrated/SourceHanSansSC-Regular.otf'
S = 1.6                                                                    # 1600 points per em, as the hosts' font size


class Poly(BasePen):
    def __init__(self, gs):
        super().__init__(gs)
        self.c, self.cur = [], None

    def _moveTo(self, p):
        self.cur = [p]; self.c.append(self.cur)

    def _lineTo(self, p):
        self.cur.append(p)

    def _curveToOne(self, a, b, c):
        p0 = self.cur[-1]
        for t in np.linspace(0, 1, 13)[1:]:
            u = 1 - t
            self.cur.append((u**3 * p0[0] + 3 * u * u * t * a[0] + 3 * u * t * t * b[0] + t**3 * c[0], u**3 * p0[1] + 3 * u * u * t * a[1] + 3 * u * t * t * b[1] + t**3 * c[1]))

    def _closePath(self):
        pass


_ft = None


def font():
    global _ft
    if _ft is None:
        _ft = TTFont(F, lazy=True)
        _ft._gs = _ft.getGlyphSet()
    return _ft


def draw(name):
    """one glyph -> 64 x 64 picture as the hosts make it, or None if it has no ink"""
    ft = font()
    pen = Poly(ft._gs)
    ft._gs[name].draw(pen)
    cs = [np.array(c, 'f8') * S for c in pen.c if len(c) >= 3]
    if not cs:
        return None
    allp = np.concatenate(cs)
    x0, y1 = np.floor(allp[:, 0].min()) - 1, np.ceil(allp[:, 1].max()) + 1
    W, H = int(np.ceil(allp[:, 0].max()) - x0) + 2, int(y1 - np.floor(allp[:, 1].min())) + 2
    if W > 4000 or H > 4000:
        return None
    acc = Image.new('1', (W, H))
    for c in cs:
        t = Image.new('1', (W, H))
        ImageDraw.Draw(t).polygon([(float(x - x0), float(y1 - y)) for x, y in c], fill=1)
        acc = ImageChops.logical_xor(acc, t)
    tile = acc.convert('L')
    box = tile.getbbox()
    if not box:
        return None
    tile = tile.crop(box)
    if tile.width > 2000 or tile.height > 2000:
        return None
    canvas = Image.new('L', (2000, 2000))
    canvas.paste(tile, ((2000 - tile.width) // 2, (2000 - tile.height) // 2))
    return np.asarray(canvas.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS))


def many(names):
    out = [draw(n) for n in names]
    return [(n, x) for n, x in zip(names, out) if x is not None]


def tables():
    ft = font()
    cmap = ft.getBestCmap()
    mapped = set(cmap.values())
    gsub = ft['GSUB'].table
    src, rev = collections.defaultdict(set), {}
    for sr in gsub.ScriptList.ScriptRecord:
        for lt, ls in [('dflt', sr.Script.DefaultLangSys)] + [(l.LangSysTag, l.LangSys) for l in sr.Script.LangSysRecord]:
            if ls is None:
                continue
            for fi in ls.FeatureIndex:
                fr = gsub.FeatureList.FeatureRecord[fi]
                for li in fr.Feature.LookupListIndex:
                    for st in gsub.LookupList.Lookup[li].SubTable:
                        st = getattr(st, 'ExtSubTable', st)
                        mp = getattr(st, 'mapping', None)
                        if isinstance(mp, dict):
                            for a, b in mp.items():
                                src[b].add(f'{fr.FeatureTag}:{lt.strip()}'); rev.setdefault(b, a)
    inv = {}
    for c, g in cmap.items():
        inv.setdefault(g, c)
    return cmap, mapped, src, rev, inv


if __name__ == '__main__':
    t0 = time.time()
    if sys.argv[1] == 'check':
        cmap = font().getBestCmap()
        z = np.load('/tmp/siclink262/cand.npz')
        ch, im = z['chars'][:400:8], z['images'][:400:8]
        mine = np.stack([draw(cmap[ord(c)]) for c in ch])
        d = np.abs(mine.astype('i2') - im.astype('i2'))
        print(f'{len(ch)} characters drawn from the outlines against the font renderer: largest difference {d.max()} of 255, mean {d.mean():.3f}; pixels on the other side of 128: {np.mean((mine >= 128) != (im >= 128)):.5f}; '
              f'{(time.time() - t0) / len(ch) * 1000:.0f} ms a glyph')
    else:
        procs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        cmap, mapped, src, rev, inv = tables()
        names = [g for g in font().getGlyphOrder() if g not in mapped and g != '.notdef']
        with get_context('spawn').Pool(procs) as pool:
            res = sum(pool.map(many, [names[i:i + 64] for i in range(0, len(names), 64)], chunksize=1), [])
        nm = np.array([n for n, _ in res])
        img = np.stack([x for _, x in res])
        tag = np.array(['|'.join(sorted(src.get(n, []))) for n in nm])
        base = np.array([inv.get(rev.get(n, ''), 0) for n in nm])
        ink = (img >= 128).mean((1, 2))
        print(f'{len(names)} glyphs without a code, {len(nm)} with ink | {time.time() - t0:.0f}s', flush=True)
        han = ((base >= 0x3400) & (base <= 0x9FFF)) | (base >= 0x20000)
        for lab, s in (('regional form of a Chinese character', han & (np.char.find(tag, 'locl') >= 0)), ('regional form of another sign', ~han & (np.char.find(tag, 'locl') >= 0)), ('upright writing', np.char.find(tag, 'vert') >= 0), ('no feature', tag == '')):
            if s.any():
                b = img[s] >= 128
                print(f'   {lab}: {s.sum()}, ink {ink[s].mean():.3f}, height {b.any(2).sum(1).mean():.1f}, width {b.any(1).sum(1).mean():.1f}')
        np.savez('/tmp/siclink262/glyphs.npz', images=img, names=nm, tag=tag, base=base)
        tr = np.load('/tmp/siclink262/up_c/train2748.npz')['images']
        np.savez('/tmp/siclink262/hv_2.npz', images=np.concatenate([tr, img]))
        k = np.flatnonzero(tag == '')
        pick = np.concatenate([np.flatnonzero(han)[::400][:36], k[::max(1, len(k) // 60)][:60]])
        sheet = np.zeros((4 * 66, 24 * 66), 'u1')
        for q, i in enumerate(pick[:96]):
            sheet[(q // 24) * 66 + 1:(q // 24) * 66 + 65, (q % 24) * 66 + 1:(q % 24) * 66 + 65] = img[i]
        Image.fromarray(sheet).resize((24 * 66 * 2, 4 * 66 * 2), Image.NEAREST).save(sys.argv[3] if len(sys.argv) > 3 else '/tmp/siclink262/glyphs.png')
