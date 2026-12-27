"""EXP262: the alignment of the official scorer (11 angles, 25 shifts, then the 60-step smooth field), for many pairs at once and on any device, without gradients.
Follows sources/participant_package_en/src/ocf/ocf_native.py (unchanged there). Used only to place the sampled practice images for the drawing step; every reported score comes from the official scorer.
usage as a test: fullalign.py      compares score with this alignment and the official score on pairs of training characters"""
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from ocfdiff import SH, filt, unit
ANGLES = sorted(range(-10, 11, 2), key=lambda a: (abs(a), a))
N = 80                                                                   # 64 + 2 * 8


@lru_cache(maxsize=None)
def turned(dev):
    """for every angle the source pixel of every pixel, as scipy's rotate(order=0) takes it; N * N = outside"""
    from scipy.ndimage import rotate
    i = np.arange(1, N * N + 1).reshape(N, N).astype('f8')
    out = [i if a == 0 else rotate(i, a, reshape=False, order=0, mode='constant', prefilter=False) for a in ANGLES]
    k = np.stack(out).round().astype('i8') - 1
    k[k < 0] = N * N
    return torch.as_tensor(k, device=dev)


def sample(x, fy, fx, mode='bilinear'):
    """x [n, c, N, N] at the places fy, fx [n, N, N] in pixels"""
    g = torch.stack((fx, fy), -1) * (2 / (N - 1)) - 1
    return F.grid_sample(x, g, mode=mode, padding_mode='zeros', align_corners=True)


def grad(x):
    """np.gradient along the last two axes"""
    gy, gx = torch.empty_like(x), torch.empty_like(x)
    gy[..., 1:-1, :], gx[..., 1:-1] = (x[..., 2:, :] - x[..., :-2, :]) / 2, (x[..., 2:] - x[..., :-2]) / 2
    gy[..., 0, :], gy[..., -1, :] = x[..., 1, :] - x[..., 0, :], x[..., -1, :] - x[..., -2, :]
    gx[..., 0], gx[..., -1] = x[..., 1] - x[..., 0], x[..., -1] - x[..., -2]
    return gy, gx


@torch.no_grad()
def smooth(fixed, target, steps=60):
    """fixed (unit mass), target [n, N, N] -> target bent towards fixed, remaining error"""
    n, dev = len(target), target.device
    r = torch.arange(N, device=dev, dtype=torch.float32)
    cy, cx = r[None, :, None].expand(n, N, N), r[None, None].expand(n, N, N)
    mov = unit(target)
    three = torch.stack((mov, *grad(mov)), 1)
    # intensities are about 1e-4: scale both so that the squares stay inside single precision (the update does not depend on the scale)
    c = 1e3
    three, fx_ = three * c, fixed * c
    flow = torch.zeros(n, 2, N, N, device=dev)
    best, keep = ((fx_ - three[:, 0])**2).sum((1, 2)), flow.clone()
    w = three
    for _ in range(steps):
        res = fx_ - w[:, 0]
        d = res[:, None] * w[:, 1:] / (w[:, 1:].square().sum(1, keepdim=True) + res[:, None]**2 + 1e-12 * c * c)
        flow = filt(flow + .8 * filt(d, 4), 1)
        flow = flow * (2 / flow.abs().amax((1, 2, 3)).clamp_min(1e-12)).clamp_max(1)[:, None, None, None]
        gy, gx = grad(flow)
        flow = flow * (.45 / (gy**2 + gx**2).sum(1).amax((1, 2)).sqrt().clamp_min(1e-12)).clamp_max(1)[:, None, None, None]
        w = sample(three, cy + flow[:, 0], cx + flow[:, 1])
        e = ((fx_ - w[:, 0])**2).sum((1, 2))
        ok = e < best
        best = torch.where(ok, e, best)
        keep = torch.where(ok[:, None, None, None], flow, keep)
    return sample(target[:, None], cy + keep[:, 0], cx + keep[:, 1], 'nearest')[:, 0], best


@torch.no_grad()
def place(q, y, warp=True, both=False):
    """q [b, 64, 64] drawings in 0..1, y [b, k, 64, 64] shapes 0/1 -> the shapes as the official scorer would move them, [b, k, 80, 80], and the chosen angles"""
    b, k = y.shape[:2]
    dev = q.device
    fixed = unit(F.pad(q, (8,) * 4))
    z = F.pad(y, (8,) * 4).reshape(b * k, -1)
    z = torch.cat((z, z.new_zeros(len(z), 1)), 1)
    err, rot = [], []
    for a in turned(str(dev)):
        r = z[:, a.reshape(-1)].view(b * k, N, N)
        m = F.pad(unit(r), (2,) * 4).view(b, k, N + 4, N + 4)
        err.append(torch.stack([(fixed[:, None] - m[..., 2 - dy:2 - dy + N, 2 - dx:2 - dx + N]).abs().sum((-2, -1)) for dy, dx in SH], -1).view(b * k, -1))
        rot.append(r)
    err, rot = torch.stack(err, 1), torch.stack(rot, 1)                                             # [bk, 11, 25], [bk, 11, N, N]
    n, idx, o = torch.arange(b * k, device=dev), err.view(b * k, -1).argmin(1), torch.tensor(SH, device=dev)

    def moved(i):
        a, s = torch.div(i, 25, rounding_mode='floor'), o[i % 25]
        r = F.pad(rot[n, a], (2,) * 4)
        g = torch.arange(N, device=dev)[None] + 2
        return r[n[:, None, None], (g - s[:, :1])[:, :, None], (g - s[:, 1:])[:, None]]
    x = moved(idx)
    if warp:
        f = fixed[:, None].expand(b, k, N, N).reshape(-1, N, N)
        x, e = smooth(f, x)
        if both:
            x2, e2 = smooth(f, moved(err[:, 0].argmin(1)))
            x = torch.where((e2 < e)[:, None, None], x2, x)
    return x.view(b, k, N, N), torch.tensor(ANGLES, device=dev)[torch.div(idx, 25, rounding_mode='floor')].view(b, k)
