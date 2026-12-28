"""EXP266 (Dec 27 evening): guess fifteen about the new Task 4 shapes: real characters shown MIRRORED, FLIPPED, TURNED or with their halves SWAPPED (the usual way of psychology laboratories to make
"novel glyphs" from characters: same ink, same strokes, same size, not in any dictionary). Builds the pictures: the 2,748 training characters and 7,252 other ordinary characters of the practice set, nine changes each.
code = change * 100000 + number of the character in pool.npz.      usage: mirror.py   ->   /tmp/siclink260/poolmr.npz (training pictures first, as predict_mac.py wants)"""
import numpy as np
z = np.load('/tmp/siclink260/pool.npz'); im, kind = z['images'], z['kind']
rng = np.random.default_rng(15)
ch = np.r_[np.arange(2748), np.sort(rng.choice(np.flatnonzero(kind == 1), 7252, replace=False))]
X = im[ch]
CH = {1: lambda a: a[:, :, ::-1], 2: lambda a: a[:, ::-1], 3: lambda a: np.rot90(a, 1, (1, 2)), 4: lambda a: np.rot90(a, 2, (1, 2)), 5: lambda a: np.rot90(a, 3, (1, 2)),
      6: lambda a: a.transpose(0, 2, 1), 7: lambda a: np.rot90(a, 2, (1, 2)).transpose(0, 2, 1), 8: lambda a: np.roll(a, 32, 2), 9: lambda a: np.roll(a, 32, 1)}
NAME = {1: 'mirrored', 2: 'upside down (flipped)', 3: 'quarter turn left', 4: 'half turn', 5: 'quarter turn right', 6: 'transposed', 7: 'transposed other way', 8: 'halves swapped left-right', 9: 'halves swapped top-bottom'}
out, code = [im[:2748]], [np.full(2748, -1)]
for k, f in CH.items():
    out.append(np.ascontiguousarray(f(X))); code.append(k * 100000 + ch)
out, code = np.concatenate(out), np.concatenate(code)
np.savez('/tmp/siclink260/poolmr.npz', images=out, code=code)
print(len(out), 'pictures;', {NAME[k]: int((code // 100000 == k).sum()) for k in CH}, '| ink', round(float((out >= 128).mean()), 4))
