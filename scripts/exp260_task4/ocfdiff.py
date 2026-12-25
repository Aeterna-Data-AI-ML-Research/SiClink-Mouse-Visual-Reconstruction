"""EXP260: the parts of synth.py (EXP252) that the drawing network needs, without its other dependencies and on any device; and the official scorer (unchanged, CPU) for lists of images."""
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
PAD, SH = 14, [(y, x) for y in range(-2, 3) for x in range(-2, 3)]


@lru_cache(maxsize=None)
def kernel(sigma, order, dev):
    import torch
    from scipy.ndimage import gaussian_filter1d
    r = int(4 * sigma + .5)
    e = np.zeros(2 * r + 1, 'f4')
    e[r] = 1
    return torch.tensor(gaussian_filter1d(e, sigma, order=order, mode='constant')[::-1].copy(), device=dev)


def filt(x, s, dy=0, dx=0):
    from torch.nn import functional as F
    r = int(4 * s + .5)
    q, a, b = x.reshape(-1, 1, *x.shape[-2:]), kernel(s, dy, x.device), kernel(s, dx, x.device)
    return F.conv2d(F.conv2d(q, a[None, None, :, None], padding=(r, 0)), b[None, None, None], padding=(0, r)).reshape(x.shape)


def fields(x, s):
    import torch
    xx, yy, xy = filt(x, s, 0, 2), filt(x, s, 2, 0), filt(x, s, 1, 1)
    return torch.stack((xx, .5 * (xx + yy) + xy, yy, .5 * (xx + yy) - xy), -3)


def unit(x):
    m = filt(x, 2)
    return m / m.sum((-2, -1), keepdim=True).clamp_min(1e-12)


def official(a):
    sys.path.insert(0, str(R / 'sources/participant_package_en'))
    from src.ocf.score import score
    return score(a[0], a[1], device='cpu', batch_size=16)


def fast(x, y, bs=64):
    """the official scorer of the package in its graphics-card version, for many images"""
    import torch
    if not torch.cuda.is_available():
        return np.asarray(official((x, y)))
    sys.path.insert(0, str(R / 'sources/participant_package_en'))
    from src.ocf.score import score
    return np.concatenate([np.asarray(score(x[i:i + 2048], y[i:i + 2048], device='cuda', batch_size=bs)) for i in range(0, len(x), 2048)])
