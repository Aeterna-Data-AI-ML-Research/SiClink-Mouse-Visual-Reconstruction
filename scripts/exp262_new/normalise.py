"""EXP262: practice images drawn the way the hosts draw. All 2,748 training pictures have their ink exactly in the middle and at most 48 pixels high and wide; our recombined ones are off centre (63 to 81% by more than 1.5 pixels), composed signs are 52 to 54 pixels large.
Recombined and composed images (kinds 2, 5, 6, 30 to 33, big composed) get the height and width of a random training picture (stretched by .75 to 1.35 at most) and its place; strokes and loose parts (3, 7, 22 to 25, big strokes) are centred and made smaller if above 48. No test recording is read.
  normalise.py images poolxv poolxn np1      writes the set with the new images in place, and np1: the 2,748 training characters and the new images only (for predict.py)
  normalise.py merge poolxv _XV np1 _N1 _XN  puts the predictions for np1 in place, both mice"""
import sys
import time
from pathlib import Path
import numpy as np
T, N, t0 = Path('/tmp/siclink260'), 2748, time.time()
BOX, FIT = [2, 5, 6, 30, 31, 32, 33, 41, 42, 43, 44], [3, 7, 22, 23, 24, 25, 40]
kinds = lambda p: p['kind'].astype('i2') if 'kind' in p.files else np.r_[np.zeros(N, 'i2'), 40 + p['fam'][N:].astype('i2')]


def box(x):
    b = x >= 64
    r, c = b.any(2), b.any(1)
    t, l, d, q = r.argmax(1), c.argmax(1), 63 - r[:, ::-1].argmax(1), 63 - c[:, ::-1].argmax(1)
    return np.stack([(t + d) / 2 - 31.5, (l + q) / 2 - 31.5, d - t + 1., q - l + 1.], 1), r.any(1)


if sys.argv[1] == 'images':
    import torch
    from torch.nn import functional as F
    a, out, new = sys.argv[2:5]
    p = np.load(T / f'{a}.npz')
    img, kind, rng = p['images'].copy(), kinds(p), np.random.default_rng(77)
    ref = box(img[:N])[0][:, 2:]
    ix = np.flatnonzero(np.isin(kind, BOX + FIT) & (np.arange(len(kind)) >= N))
    for i in range(0, len(ix), 8192):
        j = ix[i:i + 8192]
        x = img[j]
        b, ok = box(x)
        size = b[:, 2:]
        to = np.where(np.isin(kind[j], BOX)[:, None], ref[rng.integers(0, N, len(j))], np.minimum(size, size * np.minimum(1, 48 / size.max(1))[:, None]))
        s = np.where(ok[:, None], np.clip(to / size, .75, 1.35), 1)
        c = np.where(ok[:, None], b[:, :2], 0)
        th = torch.zeros(len(j), 2, 3)
        th[:, 0, 0], th[:, 1, 1] = torch.tensor(1 / s[:, 1]).float(), torch.tensor(1 / s[:, 0]).float()
        th[:, 0, 2], th[:, 1, 2] = torch.tensor(c[:, 1] / 32).float(), torch.tensor(c[:, 0] / 32).float()
        y = torch.tensor(x)[:, None].float() / 255
        y = F.grid_sample(y, F.affine_grid(th, y.shape, align_corners=False), mode='bicubic', align_corners=False).clamp(0, 1)
        img[j] = (y[:, 0] * 255).round().byte().numpy()
    v, ok = box(img[ix])
    v = v[ok]
    print(f'{a}: {len(ix)} of {len(img)} images changed; off centre by more than 1.5 px now {(np.abs(v[:, :2]).max(1) > 1.5).mean():.1%}, height {np.percentile(v[:, 2], [5, 50, 95])}, width {np.percentile(v[:, 3], [5, 50, 95])}, ink {(img[ix][::50] >= 128).mean():.3f} (before {(p["images"][ix[::50]] >= 128).mean():.3f}), empty {(~ok).sum()} | {time.time() - t0:.0f}s')
    np.savez(T / f'{out}.npz', **{k: p[k] for k in p.files if k != 'images'}, images=img)
    np.savez(T / f'{new}.npz', images=np.concatenate([img[:N], img[ix]]), index=ix)
    k = np.flatnonzero(np.isin(kind[ix], BOX))[:: max(1, len(ix) // 12)][:12]
    np.save(T / f'show_{new}.npy', np.stack([p['images'][ix[k]], img[ix[k]]]))
else:
    a, ea, new, eb, out = sys.argv[2:7]
    ix = np.load(T / f'{new}.npz')['index']
    for m in ('mice1', 'mice2'):
        x, y = np.load(T / f'e_{m}_6{ea}.npz'), np.load(T / f'e_{m}_6{eb}.npz')
        P, Y = x['pred'].copy(), y['pred']
        assert np.abs(P[:N].astype('f4') - Y[:N].astype('f4')).max() < .05 and len(Y) == N + len(ix), 'not the same models'
        P[ix] = Y[N:]
        np.savez(T / f'e_{m}_6{out}.npz', pred=P, held=x['held'], W=x['W'])
    print(f'merged {len(ix)} | {time.time() - t0:.0f}s')
