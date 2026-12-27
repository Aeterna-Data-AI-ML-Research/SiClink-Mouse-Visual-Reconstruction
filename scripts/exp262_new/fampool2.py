"""EXP262: four more families for families.py, from downloaded fonts (December 26, 2026): Tangut, Khitan Small Script, Nushu (Noto, SIL OFL 1.1, github.com/google/fonts) and Chu Nom characters that Source Han Sans SC lacks (NomNaTong 5.20, MIT, github.com/nomfoundation/font).
Scaled to fill the usual box, strokes brought to the usual width, as the other scripts in fampool.py. No test recording is read.
writes /tmp/siclink260/fampool2.npz: images (first the 2,748 training characters), fam, names      usage: python -I fampool2.py [each]"""
import sys
import time
from pathlib import Path
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
t0, T, D, Q = time.time(), Path('/tmp/siclink260'), Path('/tmp/siclink262/fonts_download'), 4
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
rng = np.random.default_rng(263)
OTF = '/Volumes/pics/kaggle/SiClink/Untitled/.cache_tmp/bowen_calibrated/SourceHanSansSC-Regular.otf'


def fit(ch, f):
    im = Image.new('L', (420, 420))
    ImageDraw.Draw(im).text((110, 80), ch, font=f, fill=255)
    b = im.getbbox()
    if b is None or max(b[2] - b[0], b[3] - b[1]) < 30:
        return np.zeros((64, 64), 'u1')
    im = im.crop(b)
    k = 50 * Q / max(im.size)
    im = im.resize((max(1, int(im.size[0] * k)), max(1, int(im.size[1] * k))), Image.Resampling.LANCZOS)
    a = np.zeros((64 * Q, 64 * Q))
    y, x = (64 * Q - im.size[1]) // 2, (64 * Q - im.size[0]) // 2
    a[y:y + im.size[1], x:x + im.size[0]] = np.asarray(im)
    m = a > 127
    w = 4 * nd.distance_transform_edt(m)[m].mean() if m.any() else 14
    r = (3.6 * Q - w) / 2
    if r > .7:
        a = 255. * (nd.distance_transform_edt(~m) <= r)
    elif r < -.7:
        a = 255. * (nd.distance_transform_edt(m) > -r)
    return np.asarray(Image.fromarray(a.astype('u1')).resize((64, 64), Image.Resampling.LANCZOS))


have = set(TTFont(OTF, lazy=True).getBestCmap())
out = {}
for name, q, a, b in (('Tangut', 'tangut/NotoSerifTangut-Regular.ttf', 0x17000, 0x18aff), ('Khitan small script', 'khitan/NotoSerifKhitanSmallScript-Regular.ttf', 0x18b00, 0x18cff),
                      ('Nushu', 'nushu/NotoSansNushu-Regular.ttf', 0x1b170, 0x1b2ff), ('Chu Nom outside our font', 'nom/NomNaTong-Regular.ttf', 0x3400, 0x10ffff)):
    p = D / q
    c = [k for k in sorted(TTFont(str(p), lazy=True).getBestCmap()) if a <= k <= b and not (name.startswith('Chu') and k in have)]
    f = ImageFont.truetype(str(p), 160)
    x = np.stack([fit(chr(c[i]), f) for i in rng.permutation(len(c))[:n]])
    ink = (x >= 128).sum((1, 2))
    out[name] = x[(ink >= 25) & (ink < 2600)]
    print(f'{name}: {len(c)} in the font, {len(out[name])} images, ink {(out[name] >= 128).mean():.3f} | {time.time() - t0:.0f}s', flush=True)
K = list(out)
np.savez(T / 'fampool2.npz', images=np.concatenate([np.load(T / 'pool.npz')['images'][:2748]] + [out[k] for k in K]), fam=np.concatenate([np.full(2748, -1)] + [np.full(len(out[k]), i) for i, k in enumerate(K)]), names=np.array(K))
Image.fromarray(np.concatenate([np.concatenate(list(out[k][:16]), 1) for k in K])).save('/tmp/siclink262/fampool2.png')
