"""EXP262: seventh guess about the new Task 4 shapes: ordinary characters drawn in ANOTHER STYLE or stroke weight. The 3,500 characters of the hosts' table (2,748 training, 340 Task 1,
the next 412) drawn by the hosts' recipe (font size 1600, ink box cut out, centred on 2000 x 2000, reduced to 500, then to 64) with six other fonts:
  serif  Noto Serif SC Regular (SIL OFL 1.1, github.com/notofonts/noto-cjk)          kai    LXGW WenKai Regular (SIL OFL 1.1, github.com/lxgw/LxgwWenKai)
  light  Source Han Sans SC Light, bold  Source Han Sans SC Bold (SIL OFL 1.1, github.com/adobe-fonts/source-han-sans): the hosts' own family, other weights
  hira   Hiragino Sans GB W3, heiti  STHeiti Light (fonts of this Mac; for this diagnosis only)
No recording is read. usage: fonts.py check            the recipe with the hosts' own font must give the training pictures
                             fonts.py all [procs]      -> /tmp/siclink262/fonts.npz (images, font, char) and the upload file /tmp/siclink262/hv_fonts.npz"""
import sys
import time
import numpy as np
from multiprocessing import get_context
from PIL import Image, ImageDraw, ImageFont
U = '/Volumes/pics/kaggle/SiClink/Untitled/'
DL = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/fonts_download/'
HOST = U + '.cache_tmp/bowen_calibrated/SourceHanSansSC-Regular.otf'
FONTS = [('serif', DL + 'noto_serif_sc/NotoSerifSC-Regular.otf', 0), ('kai', DL + 'lxgw_wenkai/LXGWWenKai-Regular.ttf', 0), ('light', DL + 'shs_light/SourceHanSansSC-Light.otf', 0),
         ('bold', DL + 'shs_bold/SourceHanSansSC-Bold.otf', 0), ('hira', '/System/Library/Fonts/Hiragino Sans GB.ttc', 0), ('heiti', '/System/Library/Fonts/STHeiti Light.ttc', 0)]


def render(job):
    path, index, s = job
    font = ImageFont.truetype(path, 1600, index=index)
    out = []
    for c in s:
        x, y, r, b = font.getbbox(c)
        if r <= x or b <= y:
            out.append(np.zeros((64, 64), 'u1')); continue
        tile = Image.new('L', (r - x, b - y))
        ImageDraw.Draw(tile).text((-x, -y), c, font=font, fill=255)
        box = tile.getbbox()
        if not box:
            out.append(np.zeros((64, 64), 'u1')); continue
        tile = tile.crop(box)
        if tile.width > 2000 or tile.height > 2000:
            out.append(np.zeros((64, 64), 'u1')); continue
        canvas = Image.new('L', (2000, 2000))
        canvas.paste(tile, ((2000 - tile.width) // 2, (2000 - tile.height) // 2))
        out.append(np.asarray(canvas.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS)))
    return np.stack(out)


if __name__ == '__main__':
    t0 = time.time()
    cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:3500]
    lv = np.load(U + 'runs/exp227_cleanroom_t1/level1.npy')
    if sys.argv[1] == 'check':
        a = render((HOST, 0, cs[:40]))
        print(f'hosts\' font, 40 characters: equal to the stored pictures pixel for pixel: {np.array_equal(a, lv[:40])}; {(time.time() - t0) / 40 * 1000:.0f} ms a picture')
        for name, path, idx in FONTS:
            b = render((path, idx, cs[1000:1012]))
            print(f'   {name:6s} ink {np.mean(b >= 128):.3f} (hosts\' font, same characters: {np.mean(lv[1000:1012] >= 128):.3f}); mean difference to the hosts\' picture {np.abs(b.astype("i2") - lv[1000:1012]).mean():.1f} of 255; empty {int((b.max((1, 2)) == 0).sum())}')
        sys.exit()
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    jobs = [(path, idx, cs[i:i + 50]) for name, path, idx in FONTS for i in range(0, 3500, 50)]
    with get_context('spawn').Pool(procs) as pool:
        img = np.concatenate(pool.map(render, jobs, chunksize=2))
    font = np.repeat(np.arange(len(FONTS)), 3500)
    char = np.tile(np.arange(3500), len(FONTS))
    ok = img.max((1, 2)) > 0
    print(f'{len(img)} pictures in {time.time() - t0:.0f} s; empty (character missing in the font): ' + ', '.join(f'{n} {int((~ok)[font == i].sum())}' for i, (n, _, _) in enumerate(FONTS)))
    print('   ink by font: ' + ', '.join(f'{n} {np.mean(img[(font == i) & ok] >= 128):.3f}' for i, (n, _, _) in enumerate(FONTS)) + f'; hosts\' font {np.mean(lv >= 128):.3f}')
    print('   mean difference to the hosts\' picture of the same character: ' + ', '.join(f'{n} {np.abs(img[(font == i)].astype("i2") - lv)[ok[font == i]].mean():.1f}' for i, (n, _, _) in enumerate(FONTS)))
    img, font, char = img[ok], font[ok], char[ok]
    np.savez('/tmp/siclink262/fonts.npz', images=img, font=font, char=char, names=np.array([f[0] for f in FONTS]))
    tr = np.load('/tmp/siclink262/up_c/train2748.npz')
    tr = tr[tr.files[0]]
    np.savez('/tmp/siclink262/hv_fonts.npz', images=np.concatenate([tr, img]))
    print(f'   written: {len(img)} pictures; upload file with {len(tr) + len(img)}')
