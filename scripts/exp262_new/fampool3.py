"""EXP262: made-up signs built like characters: two or three simple parts (radicals of Unicode 2F00-2FD5 and the sparsest third of the training characters) squeezed beside, above or inside each other, strokes brought back to the usual width.
Material: Source Han Sans SC renders of EXP227 (SIL OFL 1.1) and training images. The 343 check characters are not used as parts. No test recording is read.
writes /tmp/siclink260/fampool3.npz: images (first the 2,748 training characters), fam, names      usage: fampool3.py [each=5000]"""
import sys
import time
from pathlib import Path
import numpy as np
from multiprocessing import get_context
from PIL import Image
from scipy import ndimage as nd
T, U, Q = Path('/tmp/siclink260'), Path('/Volumes/pics/kaggle/SiClink/Untitled'), 4
LAYOUT = {'beside each other': [[(6, 6, 58, 30), (6, 33, 58, 59)], [(6, 6, 58, 24), (6, 27, 58, 59)]], 'above each other': [[(6, 7, 30, 58), (33, 7, 59, 58)], [(6, 7, 24, 58), (27, 7, 59, 58)]],
          'three parts': [[(6, 6, 58, 21), (6, 24, 58, 40), (6, 43, 58, 59)], [(6, 7, 21, 58), (24, 7, 40, 58), (43, 7, 59, 58)], [(6, 7, 28, 58), (31, 6, 59, 31), (31, 34, 59, 59)], [(6, 6, 58, 27), (6, 30, 30, 59), (33, 30, 59, 59)]],
          'one inside the other': [[(6, 6, 59, 59), (24, 20, 52, 45)]]}


def part(x, box):
    """one part, cropped, squeezed into the box (enlarged Q times), strokes of the usual width"""
    ys, xs = np.nonzero(x >= 100)
    x = x[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = (box[2] - box[0]) * Q, (box[3] - box[1]) * Q
    if x.shape[0] < .25 * x.shape[1]:                                       # flat or thin parts keep their form
        h = min(h, int(w * x.shape[0] / x.shape[1]) + 8)
    if x.shape[1] < .25 * x.shape[0]:
        w = min(w, int(h * x.shape[1] / x.shape[0]) + 8)
    m = np.asarray(Image.fromarray(x).resize((w, h), Image.Resampling.BICUBIC)) > 110
    m = np.pad(m, 8)
    s = 4 * nd.distance_transform_edt(m)[m].mean() if m.any() else 14
    r = (3.4 * Q - s) / 2
    if r > .7:
        m = nd.distance_transform_edt(~m) <= r
    elif r < -.7:
        m = nd.distance_transform_edt(m) > min(-r, 1.6)
    a = np.zeros((64 * Q, 64 * Q), bool)
    y, z = (box[0] + box[2]) * Q // 2 - m.shape[0] // 2, (box[1] + box[3]) * Q // 2 - m.shape[1] // 2
    y0, z0 = max(y, 0), max(z, 0)
    c = m[y0 - y:, z0 - z:][:64 * Q - y0, :64 * Q - z0]
    a[y0:y0 + c.shape[0], z0:z0 + c.shape[1]] = c
    return a


def make(job):
    name, seed, k = job
    r, out = np.random.default_rng(seed), []
    for _ in range(k):
        L = LAYOUT[name][r.integers(len(LAYOUT[name]))]
        a = np.zeros((64 * Q, 64 * Q), bool)
        for i, b in enumerate(L):
            src = FRAME if name == 'one inside the other' and i == 0 else PARTS
            a |= part(src[r.integers(len(src))], b)
        out.append(np.asarray(Image.fromarray((a * 255).astype('u1')).resize((64, 64), Image.Resampling.LANCZOS)))
    return name, np.stack(out)


def parts():
    if (T / 'fam3parts.npz').exists():                                       # made on the Mac, for rented machines
        z = np.load(T / 'fam3parts.npz')
        return z['parts'], z['frame']
    known = np.load(T / 'pool.npz')['images'][:2748]
    held = np.random.default_rng(9).permutation(2748)[:2748 // 8]
    ok = np.setdiff1d(np.arange(2748), held)
    ink = (known >= 128).mean((1, 2))
    simple = known[ok[ink[ok] <= np.quantile(ink, .33)]]
    z = [np.load(q) for q in sorted((U / 'runs/exp227_cleanroom_t1').glob('rest*.npz'))]
    code, im = np.array([ord(c) for q in z for c in q['chars']]), np.concatenate([q['images'] for q in z])
    rad = im[(code >= 0x2f00) & (code <= 0x2fd5)]
    p = np.concatenate([rad, rad, rad, simple])                              # radicals about as often as simple characters
    p = p[(p >= 128).sum((1, 2)) > 40]
    m = p >= 128
    empty = m[:, 26:44, 24:42].mean((1, 2)) < .02                             # parts with an empty middle can hold another one
    wide = (m.any(1).sum(1) > 40) & (m.any(2).sum(1) > 40)
    return p, p[empty & wide]


PARTS, FRAME = parts()
if __name__ == '__main__':
    t0, n = time.time(), int(dict(a.split('=') for a in sys.argv[1:]).get('each', 5000))
    print(f'{len(PARTS)} parts, {len(FRAME)} frames', flush=True)
    jobs = [(k, 1000 * i + j, n // 20) for i, k in enumerate(LAYOUT) for j in range(20)]
    with get_context('fork').Pool(5) as p:
        r = p.map(make, jobs, chunksize=1)
    out = {k: np.concatenate([x for q, x in r if q == k]) for k in LAYOUT}
    for k, x in out.items():
        print(f'{k}: {len(x)} images, ink {(x >= 128).mean():.3f} | {time.time() - t0:.0f}s')
    np.savez(T / 'fampool3.npz', images=np.concatenate([np.load(T / 'pool.npz')['images'][:2748]] + list(out.values())), fam=np.concatenate([np.full(2748, -1)] + [np.full(len(x), i) for i, x in enumerate(out.values())]), names=np.array(list(out)))
    Image.fromarray(np.concatenate([np.concatenate(list(x[::n // 16][:16]), 1) for x in out.values()])).save('/tmp/siclink262/fampool3.png')
