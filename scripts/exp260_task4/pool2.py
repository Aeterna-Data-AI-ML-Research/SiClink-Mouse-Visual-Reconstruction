"""EXP260: many more practice images, all made from the ones in pool.npz (same sources and licences). The 343 check characters are never used as material; recombined images of pool.npz that contain a half of them are switched off (kind 9).
kind 4: characters stretched, moved, thicker or thinner; kind 5: halves of two characters; kind 6: a half replaced twice (three characters); kind 7: random strokes, more of them
writes /tmp/siclink260/poolx.npz      usage: pool2.py [variants=110000] [halves=110000] [thirds=40000]"""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
from pool import cut, strokes
from multiprocessing import get_context
T = Path('/tmp/siclink260')


def swap(a, b, axis, pa, pb, dev):
    """a up to its cut, then b from its cut on"""
    g = torch.arange(64, device=dev)[None]
    s = g - pa[:, None] + pb[:, None]
    i = s.clamp(0, 63)
    if axis == 0:
        y = b.gather(1, i[:, :, None].expand(-1, -1, 64)) * (s <= 63)[:, :, None]
        return torch.where((g >= pa[:, None])[:, :, None], y, a)
    y = b.gather(2, i[:, None].expand(-1, 64, -1)) * (s <= 63)[:, None]
    return torch.where((g >= pa[:, None])[:, None], y, a)


if __name__ == '__main__':
    t0, arg = time.time(), dict(a.split('=') for a in sys.argv[1:])
    dev = 'cuda' if torch.cuda.is_available() else 'mps'
    n4, n5, n6 = (int(arg.get(k, d)) for k, d in (('variants', 110000), ('halves', 110000), ('thirds', 40000)))
    p = np.load(T / 'pool.npz')
    img, kind = p['images'], p['kind'].copy()
    held = np.random.default_rng(9).permutation(2748)[:343]
    rng = np.random.default_rng(2)
    torch.manual_seed(2)
    base = img[np.setdiff1d(np.flatnonzero(kind < 2), held)]
    # recombined images of pool.npz with a half of a check character: more than 97% of the ink of an upper, lower, left or right part in common
    X = torch.tensor(img[kind == 2] >= 128, device=dev).float()
    H = torch.tensor(img[held] >= 128, device=dev).float()
    bad = torch.zeros(len(X), dtype=torch.bool, device=dev)
    for ax in (0, 1):
        for half in (slice(0, 26), slice(38, 64)):
            a, h = (X[:, half], H[:, half]) if ax == 0 else (X[:, :, half], H[:, :, half])
            a, h = a.reshape(len(a), -1), h.reshape(len(h), -1)
            i = a @ h.T
            for d in range(-3, 4):                                                       # the second half may have been moved
                hd = torch.roll(H, d, 1 + ax)
                hd = (hd[:, half] if ax == 0 else hd[:, :, half]).reshape(len(h), -1)
                i = a @ hd.T
                u = a.sum(1)[:, None] + hd.sum(1)[None] - i
                bad |= ((i / u.clamp_min(1) > .97) & (hd.sum(1)[None] > 60)).any(1)
    k2 = np.flatnonzero(kind == 2)
    kind[k2[bad.cpu().numpy()]] = 9
    print(f'recombined images with a half of a check character: {int(bad.sum())} of {len(k2)} | {time.time() - t0:.0f}s', flush=True)
    B = torch.tensor(base, device=dev).float() / 255
    out = []
    for i in range(0, n4, 5000):
        x = B[torch.as_tensor(rng.integers(0, len(B), min(5000, n4 - i)), device=dev)][:, None]
        n = len(x)
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev)
        th = torch.zeros(n, 2, 3, device=dev)
        th[:, 0, 0], th[:, 1, 1], th[:, 0, 1], th[:, 0, 2], th[:, 1, 2] = 1 / u(.8, 1.06), 1 / u(.8, 1.06), u(-.04, .04), u(-.07, .07), u(-.07, .07)
        y = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)
        z = F.avg_pool2d(y, 3, 1, 1)
        w = u(-1, 1)[:, None, None, None]                                                # w > 0 thicker, w < 0 thinner
        y = torch.where(w > .35, (y + 1.2 * w * z).clamp(0, 1), torch.where(w < -.35, (y - .9 * -w * (1 - z)).clamp(0, 1) * 1.15, y)).clamp(0, 1)
        out.append((y[:, 0] * 255).round().byte().cpu().numpy())
    for n, times in ((n5, 1), (n6, 2)):
        a = None
        ok = [cut(base, ax) for ax in (0, 1)]
        ax_of = rng.integers(0, 2, n)
        for ax in (0, 1):
            pos, ink = ok[ax]
            good = np.flatnonzero(ink <= 2)
            i, j = rng.choice(good, (ax_of == ax).sum()), rng.choice(good, (ax_of == ax).sum())
            x = swap(B[torch.as_tensor(i, device=dev)], B[torch.as_tensor(j, device=dev)], ax, *(torch.as_tensor(pos[q], device=dev) for q in (i, j)), dev)
            if times == 2:                                                               # and the other direction with a third character
                q = (x * 255).round().byte().cpu().numpy()
                pp, ii = cut(q, 1 - ax)
                pos2, ink2 = ok[1 - ax]
                j = rng.choice(np.flatnonzero(ink2 <= 2), len(x))
                x = swap(x, B[torch.as_tensor(j, device=dev)], 1 - ax, torch.as_tensor(pp, device=dev), torch.as_tensor(pos2[j], device=dev), dev)
            out.append((x * 255).round().byte().cpu().numpy())
    with get_context('spawn').Pool(8) as q:
        rnd = np.concatenate(q.map(strokes, range(1000, 1080)))
    new = np.concatenate(out + [rnd])
    k = np.repeat([4, 5, 6, 7], [n4, n5, n6, len(rnd)]).astype('u1')
    np.savez(T / 'poolx.npz', images=np.concatenate([img, new]), kind=np.concatenate([kind, k]))
    f = np.concatenate([kind, k])
    a = np.concatenate([img, new])
    print('images', len(a), 'by kind', np.bincount(f), 'ink', [round(float((a[f == q][:4000] >= 128).mean()), 3) for q in range(8)], f'| {time.time() - t0:.0f}s')
    np.save(T / 'show.npy', np.stack([a[f == q][:12] for q in (1, 2, 4, 5, 6, 7)]))
