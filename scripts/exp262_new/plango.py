"""EXP262: eighth guess about the new Task 4 shapes: rare Unicode characters that the hosts' font (Source Han Sans SC) does NOT contain (extensions B to J, compatibility supplement: about 72,500), drawn in the same style by
Plangothic (SIL OFL 1.1, built on Source Han Sans, github.com/Fitzgerald-Porthmouth-Koenigsegg/Plangothic_Project, V2.9.5795) with the hosts' recipe (fonts.py: size 1600, ink box centred on 2000 x 2000, to 500, to 64).
Runs on the rented machine; needs P1.ttf, P2.ttf, codes.npy, train2748.npz in /tmp/siclink260. Writes hv_0.npz (2,748 training pictures first), hv_index.npz and plango.npz (images, code).      usage: plango.py procs"""
import sys
import time
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont
X = '/tmp/siclink260/'
SZ, CA = 400, 500                                                      # a quarter of the hosts' size: 16 times faster, mean difference 1.6 of 255, .6% of the pixels on the other side of 128


def render(job):
    path, codes = job
    font = ImageFont.truetype(path, SZ)
    out = []
    for c in codes:
        c = chr(int(c))
        x, y, r, b = font.getbbox(c)
        e = np.zeros((64, 64), 'u1')
        if r > x and b > y:
            tile = Image.new('L', (r - x, b - y))
            ImageDraw.Draw(tile).text((-x, -y), c, font=font, fill=255)
            box = tile.getbbox()
            if box and box[2] - box[0] <= CA and box[3] - box[1] <= CA:
                tile = tile.crop(box)
                v = Image.new('L', (CA, CA))
                v.paste(tile, ((CA - tile.width) // 2, (CA - tile.height) // 2))
                e = np.asarray(v.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS))
        out.append(e)
    return np.stack(out)


if __name__ == '__main__':
    t0 = time.time()
    z = np.load(X + 'codes.npy')                                        # [n, 2]: font 1 or 2, code
    few = z[z[:, 0] == 1][::1500, 1][:24]
    a = render((X + 'P1.ttf', few)); SZ, CA = 1600, 2000; b = render((X + 'P1.ttf', few)); SZ, CA = 400, 500
    print(f'quarter size against the hosts\' size, 24 characters: mean difference {np.abs(a.astype("i2") - b).mean():.2f} of 255, pixels on the other side of 128 {np.mean((a >= 128) != (b >= 128)):.3%}', flush=True)
    jobs = [(X + f'P{f}.ttf', z[z[:, 0] == f][i:i + 100, 1]) for f in (1, 2) for i in range(0, int((z[:, 0] == f).sum()), 100)]
    code = np.concatenate([j[1] for j in jobs])
    with Pool(int(sys.argv[1])) as pool:
        img = np.concatenate(pool.map(render, jobs, chunksize=2))
    ok = img.max((1, 2)) > 0
    print(f'{len(img)} pictures in {time.time() - t0:.0f} s, empty {int((~ok).sum())}, ink {np.mean(img[ok] >= 128):.3f}', flush=True)
    img, code = img[ok], code[ok]
    np.savez(X + 'plango.npz', images=img, code=code)
    tr = np.load(X + 'train2748.npz'); tr = tr[tr.files[0]]
    np.savez(X + 'hv_0.npz', images=np.concatenate([tr, img]))
    np.savez(X + 'hv_index.npz', variant=np.zeros(len(img), 'i2'), a=np.arange(len(img)), b=np.arange(len(img)))
