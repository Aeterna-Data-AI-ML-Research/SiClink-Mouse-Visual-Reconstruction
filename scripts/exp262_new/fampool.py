"""EXP262: what sort of shapes are the 600 new ones? Families of images that the practice set lacks, in the style of the competition. A DIAGNOSIS (families.py); the images are made without looking at any test recording.
writes /tmp/siclink260/fampool.npz: images (first the 2,748 training characters), fam, names      usage: fampool.py [each=2500]"""
import sys, time
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from fontTools.ttLib import TTFont
t0, T = time.time(), Path('/tmp/siclink260')
U = Path('/Volumes/pics/kaggle/SiClink/Untitled')
OTF = str(U / '.cache_tmp/bowen_calibrated/SourceHanSansSC-Regular.otf')
S, SUP = Path('/System/Library/Fonts'), Path('/System/Library/Fonts/Supplemental')
n = int(dict(a.split('=') for a in sys.argv[1:]).get('each', 2500))
rng = np.random.default_rng(262)
p = np.load(T / 'pool.npz')
known, font = p['images'][p['kind'] == 0], p['images'][p['kind'] == 1]
base = np.concatenate([known, font[rng.choice(len(font), 9000, replace=False)]])
z = [np.load(q) for q in sorted((U / 'runs/exp227_cleanroom_t1').glob('rest*.npz'))]
z = dict(chars=np.concatenate([q['chars'] for q in z]), images=np.concatenate([q['images'] for q in z]))
Q = 4


code = np.array([ord(c) for c in z['chars']])                                    # EXP227 rendered every character of the font
rg = lambda *r: z['images'][np.concatenate([np.flatnonzero((code >= a) & (code <= b)) for a, b in r])]
out = {}


def add(name, x, lo=25):
    x = np.asarray(x, 'u1')
    ink = (x >= 128).sum((1, 2))
    x = x[(ink >= lo) & (ink < 2600)]
    out[name] = x[rng.permutation(len(x))[:n]]
    print(f'{name}: {len(out[name])} images, ink {(out[name] >= 128).mean():.3f} | {time.time() - t0:.0f}s', flush=True)


add('Korean syllables', rg((0xac00, 0xd7a3)))
add('bopomofo and single Korean letters', rg((0x3105, 0x312f), (0x31a0, 0x31bf), (0x3131, 0x318e)), 10)
add('Japanese kana', rg((0x3041, 0x3096), (0x30a1, 0x30fa), (0x31f0, 0x31ff)))
add('radicals and single strokes', rg((0x2e80, 0x2fdf), (0x31c0, 0x31ef)), 10)
add('Latin, Greek, Cyrillic, digits', rg((0x30, 0x39), (0x41, 0x5a), (0x61, 0x7a), (0xc0, 0x24f), (0x370, 0x4ff)))


def fit(ch, f):                                                                       # other fonts: scaled to fill the usual box, strokes brought to a similar width
    im = Image.new('L', (400, 400)); ImageDraw.Draw(im).text((100, 60), ch, font=f, fill=255)
    b = im.getbbox()
    if b is None or min(b[2] - b[0], b[3] - b[1]) < 12:
        return np.zeros((64, 64), 'u1')
    im = im.crop(b); k = 50 * Q / max(im.size)
    im = im.resize((max(1, int(im.size[0] * k)), max(1, int(im.size[1] * k))), Image.Resampling.LANCZOS)
    a = np.zeros((64 * Q, 64 * Q)); y, x = (64 * Q - im.size[1]) // 2, (64 * Q - im.size[0]) // 2
    a[y:y + im.size[1], x:x + im.size[0]] = np.asarray(im)
    m = a > 127; w = 4 * nd.distance_transform_edt(m)[m].mean() if m.any() else 14        # width of the strokes
    r = (3.6 * Q - w) / 2
    if r > .7:
        a = 255. * (nd.distance_transform_edt(~m) <= r)
    elif r < -.7:
        a = 255. * (nd.distance_transform_edt(m) > -r)
    return np.asarray(Image.fromarray(a.astype('u1')).resize((64, 64), Image.Resampling.LANCZOS))


def script(files):
    r = []
    for q in files:
        try:
            c, f = sorted(TTFont(str(q), lazy=True, fontNumber=0).getBestCmap()), ImageFont.truetype(str(q), 160)
        except Exception as e_:
            print('left out', q.name, e_); continue
        r += [(k, f) for k in c if k > 0x300 and not 0x2000 <= k < 0x2100]
    return [fit(chr(r[i][0]), r[i][1]) for i in rng.permutation(len(r))[:int(1.3 * n)]]


add('Yi', script([SUP / 'NotoSansYi-Regular.ttf']))
add('other scripts', script([SUP / f'NotoSans{x}-Regular.ttf' for x in ('Miao', 'Vai', 'Lisu', 'LinearA', 'LinearB', 'Cuneiform', 'Bamum', 'Cypriot', 'OldHungarian', 'PhagsPa', 'Ugaritic', 'Carian', 'OldTurkic', 'MendeKikakui', 'PahawhHmong', 'WarangCiti')]))
pickb = lambda: base[rng.choice(len(base), n)]
add('mirrored left to right', pickb()[:, :, ::-1])
add('upside down', pickb()[:, ::-1])
x = pickb(); add('turned by 90 degrees', np.concatenate([np.rot90(x[::2], 1, (1, 2)), np.rot90(x[1::2], -1, (1, 2))]))
a, b, c, d = (pickb() for _ in range(4)); q = a.copy(); q[:, :32, 32:], q[:, 32:, :32], q[:, 32:, 32:] = b[:, :32, 32:], c[:, 32:, :32], d[:, 32:, 32:]
add('four quarters of four characters', q)
add('two characters on top of each other', np.maximum(pickb(), pickb()))


def parts(x):
    l, k = nd.label(x >= 100, np.ones((3, 3)))
    return [np.where(nd.binary_dilation(l == i, iterations=1), x, 0) for i in range(1, k + 1) if (l == i).sum() >= 12]


r1, r2, r3 = [], [], []
P = [parts(x) for x in base[rng.choice(len(base), 4000)]]
fl = [y for q in P for y in q]
for q in P:
    if len(q) >= 3:
        r1.append(np.max([q[i] for i in rng.permutation(len(q))[:max(1, int(len(q) * rng.uniform(.4, .75)))]], 0))
for _ in range(n + 300):
    a = np.zeros((64, 64), 'u1')
    for i in rng.choice(len(fl), rng.integers(2, 7)):
        y = fl[i]; ys, xs = np.nonzero(y); h, w = np.ptp(ys) + 1, np.ptp(xs) + 1
        t, u = rng.integers(3, max(4, 61 - h)), rng.integers(3, max(4, 61 - w)); y = y[ys.min():ys.min() + h, xs.min():xs.min() + w]
        a[t:t + h, u:u + w] = np.maximum(a[t:t + h, u:u + w], y[:64 - t, :64 - u])
    r2.append(a)
for i in rng.permutation(len(fl))[:2 * n]:
    y = fl[i]; ys, xs = np.nonzero(y); y = y[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if min(y.shape) < 8: continue
    im = Image.fromarray(y); k = 52 / max(im.size); im = im.resize((max(1, int(im.size[0] * k)), max(1, int(im.size[1] * k))), Image.Resampling.LANCZOS)
    a = np.zeros((64, 64), 'u1'); t, u = (64 - im.size[1]) // 2, (64 - im.size[0]) // 2; a[t:t + im.size[1], u:u + im.size[0]] = np.asarray(im); r3.append(a)
add('characters with parts erased', r1); add('parts of characters at random places', r2); add('one part, enlarged', r3)
g = []
for _ in range(n + 100):                                                              # tidy strokes on a grid, one width
    im = Image.new('L', (64 * Q, 64 * Q)); D = ImageDraw.Draw(im); k = rng.integers(3, 6); G = np.linspace(8, 56, k); w = rng.uniform(3, 4.6) * Q
    for _ in range(rng.integers(3, 12)):
        i, j = rng.integers(0, k, 2); o = [(0, 1), (1, 0), (1, 1), (1, -1)][rng.choice(4, p=[.36, .36, .14, .14])]; m = rng.integers(1, k)
        i2, j2 = np.clip(i + m * o[0], 0, k - 1), np.clip(j + m * o[1], 0, k - 1)
        D.line([(G[j] * Q, G[i] * Q), (G[j2] * Q, G[i2] * Q)], fill=255, width=int(w))
    g.append(np.asarray(im.resize((64, 64), Image.Resampling.LANCZOS)))
add('strokes on a grid', g)
names = list(out)
np.savez(T / 'fampool.npz', images=np.concatenate([p['images'][:2748]] + [out[k] for k in names]), fam=np.concatenate([np.full(2748, -1)] + [np.full(len(out[k]), i) for i, k in enumerate(names)]), names=np.array(names))
W = [out[k][:16] for k in names]
Image.fromarray(np.concatenate([np.concatenate(list(np.pad(w, ((0, 16 - len(w)), (0, 0), (0, 0)))), 1) for w in W])).save('/tmp/siclink262/fampool.png')
print(f'{sum(map(len, out.values()))} images | {time.time() - t0:.0f}s')
