"""EXP262: are the new Task 4 shapes halves of TRAINING characters put together in new pairs? The images for that test.
Seen on December 26 (design.py to design4.py, diagnosis): the 300 shapes of a mouse fall into groups that share a frame or a right or lower part, far more than training characters do.
Variants (a = character that gives the left / upper part, b = the right / lower part):
  0 LR, each character cut at its emptiest column, parts moved so that the cuts meet, ink centred       (all pairs of the characters with a clean cut)
  1 LR, each character cut at its emptiest column, parts left where they are                             (the same pairs)
  2 TB, as 0 with rows                                                                                   (all pairs)
  3 TB, as 1 with rows
  4 LR, every character cut at column 32, parts left where they are                                      (random pairs of all 2,748)
  5 TB, every character cut at row 32
usage: halves3.py make                 rented machine, training pictures only: writes hv_{k}.npz (2,748 training pictures first, then up to 250,000 images) and hv_index.npz
       halves3.py project k            after predict.py hv_{k} _hv ...: the predictions in the coordinates of dec.data (lin_{mouse}.npz from this computer, made from training data only)
       from halves3 import images      images(base, variant, a, b) -> the same pictures again, anywhere"""
import sys
from pathlib import Path
import numpy as np
T, N, CH = Path('/tmp/siclink260'), 2748, 250000


def cut(x, axis):
    """the emptiest line near the middle (as pool.py): position and ink on that line; axis 1 = a column (left / right), axis 0 = a row"""
    p = (x >= 128).sum(2 if axis == 0 else 1).astype('f4')
    q = p[:, 20:45] + .02 * np.abs(np.arange(20, 45) - 32)
    k = q.argmin(1)
    return k + 20, p[np.arange(len(x)), k + 20]


def centre(x):
    """whole-pixel shift that puts the middle of the ink in the middle of the picture"""
    b = x >= 64
    r, c = b.any(2), b.any(1)
    t, l, d, q = r.argmax(1), c.argmax(1), 63 - r[:, ::-1].argmax(1), 63 - c[:, ::-1].argmax(1)
    dy, dx = np.floor(31.5 - (t + d) / 2 + .5).astype(int), np.floor(31.5 - (l + q) / 2 + .5).astype(int)
    dy[~r.any(1)], dx[~r.any(1)] = 0, 0
    g = np.arange(64)
    sy, sx = g[None] - dy[:, None], g[None] - dx[:, None]
    oky, okx = (sy >= 0) & (sy < 64), (sx >= 0) & (sx < 64)
    y = np.take_along_axis(x, np.clip(sy, 0, 63)[:, :, None], 1) * oky[:, :, None]
    return (np.take_along_axis(y, np.clip(sx, 0, 63)[:, None, :], 2) * okx[:, None, :]).astype('u1')


def lr(base, a, b, pos, mode):
    """left part of a, right part of b. mode 0: cuts meet, then centred; 1: parts stay in place; 2: both cut at column 32"""
    g = np.arange(64)[None]
    A, B = base[a], base[b]
    if mode == 2:
        return np.where(g[:, None, :] >= 32, B, A)
    pa, pb = pos[a][:, None], pos[b][:, None]
    if mode == 1:
        return np.maximum(A * (g < pa)[:, None, :], B * (g >= pb)[:, None, :]).astype('u1')
    src = g - pa + pb
    y = np.take_along_axis(B, np.clip(src, 0, 63)[:, None, :].repeat(64, 1), 2) * (src <= 63)[:, None, :]
    return centre(np.where((g >= pa)[:, None, :], y, A).astype('u1'))


def images(base, variant, a, b, pos=None):
    """the pictures of one variant for the pairs (a, b); pos: cut positions (computed if not given)"""
    tb = variant in (2, 3, 5)
    x = base.transpose(0, 2, 1) if tb else base
    if pos is None:
        pos = cut(base, 0 if tb else 1)[0]
    y = lr(x, np.asarray(a), np.asarray(b), pos, {0: 0, 1: 1, 2: 0, 3: 1, 4: 2, 5: 2}[variant])
    return np.ascontiguousarray(y.transpose(0, 2, 1) if tb else y)


def pairs(base, rng):
    """(variant, a, b) of every image, in the order of the files"""
    out = []
    for axis, vs in ((1, (0, 1)), (0, (2, 3))):
        pos, ink = cut(base, axis)
        ok = np.flatnonzero(ink <= 2)
        a, b = (z.ravel() for z in np.meshgrid(ok, ok, indexing='ij'))
        k = a != b
        for v in vs:
            out.append((np.full(k.sum(), v), a[k], b[k]))
    for v in (4, 5):
        a, b = rng.integers(0, N, 260000), rng.integers(0, N, 260000)
        k = np.flatnonzero(a != b)[:250000]
        out.append((np.full(len(k), v), a[k], b[k]))
    return [np.concatenate([o[i] for o in out]) for i in range(3)]


if __name__ == '__main__':
    base = np.load(T / 'train2748.npz')['images']
    if sys.argv[1] == 'make':
        v, a, b = pairs(base, np.random.default_rng(3))
        np.savez(T / 'hv_index.npz', variant=v, a=a, b=b)
        print('images per variant', np.bincount(v).tolist(), 'files', -(-len(v) // CH), flush=True)
        for k in range(-(-len(v) // CH)):
            s = slice(k * CH, (k + 1) * CH)
            x = np.concatenate([images(base, u, a[s][v[s] == u], b[s][v[s] == u]) for u in np.unique(v[s])])     # variants are stored one after the other, so the order is kept
            assert len(x) == len(v[s])
            np.savez(T / f'hv_{k}.npz', images=np.concatenate([base, x]))
            print(f'file {k}: {len(x)} images, ink {(x[::97] >= 128).mean():.3f} (training pictures {(base >= 128).mean():.3f})', flush=True)
    else:
        k = sys.argv[2]
        for m in ('mice1', 'mice2'):
            p, z = np.load(T / f'e_{m}_6_hv.npz')['pred'].astype('f4'), np.load(T / f'lin_{m}.npz')
            q = p @ z['lin'] + z['off']
            np.save(f'/workspace/siclink/out/hvP_{m}_{k}.npy', q[N:].astype('f2'))
            if k == '0':
                np.save(f'/workspace/siclink/out/hvK_{m}.npy', q[:N].astype('f4'))
        print(f'file {k} projected', flush=True)
