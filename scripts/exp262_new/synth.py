"""EXP262: made-up characters from the hosts' own stock of simple parts. The 40 rare characters of Task 1 are all two of 22 simple characters beside or above each other (不井千口土大女子山川工弓心斤日月木水火牛王石).
Of the 968 possible pairs, 616 to 659 do not exist as a character anywhere in Unicode: about the 600 "novel glyphs beyond existing dictionaries" of Task 4. This script draws all pairs the way a program would:
each part rendered exactly as the hosts render a character (Source Han Sans SC 2.005, as EXP227 generator.py), squeezed, put together, centred, reduced to 64 x 64.
Variants (the hosts' program is unknown): 0 / 1 squeezed in one direction only, small / larger gap; 2 / 3 both parts at half size, small / larger gap; 4 squeezed in one direction, strokes brought back to the usual width.
Variant 5: a wider stock (the parts above and the 67 Task 1 characters that are not composed), as variant 0. No recording is read.
writes /tmp/siclink262/synth.npz (images, op, a, b, variant, exists) and the upload file for the rented machine.      usage: synth.py"""
import re
import sys
import time
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
R = Path(__file__).resolve().parents[2]
F = '/Volumes/pics/kaggle/SiClink/Untitled/.cache_tmp/bowen_calibrated/SourceHanSansSC-Regular.otf'
t0 = time.time()
font = ImageFont.truetype(F, 1600)
STOCK = list('不井千口土大女子山川工弓心斤日月木水火牛王石')
MORE = list('工寸小口山巾川广门弓子女井专木犬车巨牙止曰日贝见牛手长月氏斗心尺丑巴未末示甘世戊东目且甲申田由央皿生乍丘白瓜册头皮耳页虫朱臼自舟米非革')


def tile(c):
    x, y, r, b = font.getbbox(c)
    t = Image.new('L', (r - x, b - y))
    ImageDraw.Draw(t).text((-x, -y), c, font=font, fill=255)
    return t.crop(t.getbbox())


def finish(t):
    """as the hosts: centred on 2000 x 2000, to 500, to 64"""
    if t.width > 1900 or t.height > 1900:
        k = 1900 / max(t.width, t.height)
        t = t.resize((int(t.width * k), int(t.height * k)), Image.Resampling.LANCZOS)
    c = Image.new('L', (2000, 2000))
    c.paste(t, ((2000 - t.width) // 2, (2000 - t.height) // 2))
    return np.asarray(c.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS))


def thicken(t, want):
    m = np.asarray(t) > 127
    if not m.any():
        return t
    have = 4 * nd.distance_transform_edt(np.pad(m, 4))[np.pad(m, 4)].mean()
    r = (want - have) / 2
    if r > 2:
        m = nd.distance_transform_edt(~np.pad(m, int(r) + 2)) <= r
    return Image.fromarray((m * 255).astype('u1'))


def compose(op, ta, tb, variant, want):
    gap = (40, 120, 40, 120, 80, 40)[variant]
    if variant in (2, 3):
        ta, tb = (t.resize((t.width // 2, t.height // 2), Image.Resampling.LANCZOS) for t in (ta, tb))
    elif op == 0:
        ta, tb = (t.resize((t.width // 2, t.height), Image.Resampling.LANCZOS) for t in (ta, tb))
    else:
        ta, tb = (t.resize((t.width, t.height // 2), Image.Resampling.LANCZOS) for t in (ta, tb))
    if variant == 4:
        ta, tb = thicken(ta, want), thicken(tb, want)
    if op == 0:
        w, h = ta.width + tb.width + gap, max(ta.height, tb.height)
        c = Image.new('L', (w, h))
        c.paste(ta, (0, (h - ta.height) // 2)); c.paste(tb, (ta.width + gap, (h - tb.height) // 2))
    else:
        w, h = max(ta.width, tb.width), ta.height + tb.height + gap
        c = Image.new('L', (w, h))
        c.paste(ta, ((w - ta.width) // 2, 0)); c.paste(tb, ((w - tb.width) // 2, ta.height + gap))
    return finish(c)


OPS = '⿰⿱'
ids = {}
for line in open(R / 'runs/exp262/ids_download/ids.txt', encoding='utf-8'):
    if not line.startswith('#'):
        p = line.rstrip('\n').split('\t')
        if len(p) >= 3:
            ids[p[1]] = [re.sub(r'\[[^\]]*\]', '', q) for q in p[2:]]
VAR = {'氵': '水', '忄': '心', '灬': '火', '牜': '牛', '𤣩': '王', '⺩': '王', '氺': '水', '巛': '川', '⺼': '月'}
real = {}
for c, alts in ids.items():
    for s in alts:
        if len(s) == 3 and s[0] in OPS:
            real.setdefault((OPS.index(s[0]), VAR.get(s[1], s[1]), VAR.get(s[2], s[2])), c)
wide = STOCK + [c for c in MORE if c not in STOCK]
T = {c: tile(c) for c in wide}
m = np.asarray(T['土']) > 127
want = 4 * nd.distance_transform_edt(np.pad(m, 4))[np.pad(m, 4)].mean()
print(f'{len(STOCK)} parts, wider stock {len(wide)}; usual stroke width at this size {want:.0f}; a whole character is about {T["木"].size} points', flush=True)
img, meta = [], []
for v in range(6):
    st = wide if v == 5 else STOCK
    for op in (0, 1):
        for a in st:
            for b in st:
                if v == 5 and a in STOCK and b in STOCK:
                    continue
                img.append(compose(op, T[a], T[b], v, want)); meta.append((v, op, a, b, real.get((op, a, b), '')))
    print(f'variant {v}: {sum(q[0] == v for q in meta)} images, ink {np.mean([(x >= 128).mean() for x, q in zip(img, meta) if q[0] == v]):.3f} | {time.time() - t0:.0f}s', flush=True)
img = np.stack(img)
v, op, a, b, ex = (np.array(x) for x in zip(*meta))
b0 = img[v == 0] >= 128
print(f'variant 0: height {b0.any(2).sum(1).mean():.1f}, width {b0.any(1).sum(1).mean():.1f}; pairs that exist as a character: {np.sum((v == 0) & (ex != ""))} of {np.sum(v == 0)}')
np.savez('/tmp/siclink262/synth.npz', images=img, variant=v, op=op, a=a, b=b, exists=ex)
base = np.load('/tmp/siclink262/up_c/train2748.npz')['images']
np.savez('/tmp/siclink262/hv_1.npz', images=np.concatenate([base, img]))
sheet = np.zeros((6 * 68, 24 * 68), 'u1')
pick = [(0, '日', '千'), (0, '女', '千'), (0, '火', '弓'), (0, '口', '口'), (0, '土', '王'), (0, '木', '石'), (1, '山', '火'), (1, '日', '口'), (1, '大', '心'), (1, '口', '木'), (1, '千', '日'), (1, '王', '山')]
for r in range(5):
    for q, (o_, a_, b_) in enumerate(pick):
        i = np.flatnonzero((v == r) & (op == o_) & (a == a_) & (b == b_))[0]
        sheet[r * 68 + 2:r * 68 + 66, q * 68 + 2:q * 68 + 66] = img[i]
for q in range(24):
    sheet[5 * 68 + 2:5 * 68 + 66, q * 68 + 2:q * 68 + 66] = base[q * 97]
Image.fromarray(sheet).resize((24 * 68 * 2, 6 * 68 * 2), Image.NEAREST).save(sys.argv[1] if len(sys.argv) > 1 else '/tmp/siclink262/synth.png')
