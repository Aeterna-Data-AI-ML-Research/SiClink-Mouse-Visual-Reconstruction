"""EXP260: a faster form of the differentiable score in mbr.py. Same numbers? How much faster? Practice images only."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from ocfdiff import PAD, SH, fields, filt, unit, kernel
from dec import T
dev = 'cuda'
bi = torch.as_tensor((np.load(T / 'poolo.npz')['images'][:4000] >= 128).astype('f4'), device=dev)
L = 64 + 2 * PAD


def old(q, y):
    B, k_ = len(y), len(y) // len(q)
    many = lambda x: x[:, None].expand(-1, k_, *x.shape[1:]).reshape(B, *x.shape[1:])
    a1 = F.pad(q, (PAD,) * 4)
    a_ = many(a1.detach())
    with torch.no_grad():
        z = F.pad(y, (PAD + 3,) * 4)
        u, v = unit(a_), unit(z[:, 1:-1, 1:-1])
        k = torch.stack([(u - v[:, 2 - yy:2 - yy + L, 2 - x:2 - x + L]).abs().sum((-2, -1)) for yy, x in SH], -1).argmin(1)
        o = torch.tensor(SH, device=dev)[k]
        r = torch.arange(L + 2, device=dev)[None] + 2
        z = z[torch.arange(B, device=dev)[:, None, None], (r - o[:, :1])[:, :, None], (r - o[:, 1:])[:, None]]
    num = den = 0.
    for s in (1, 2, 4):
        f = fields(a1, s)
        e = many(filt(f.square().sum(1), 2).clamp_min(1e-12))
        f = many(f)
        with torch.no_grad():
            h = fields(z, s)
            b = filt(h.square().sum(1), 2).clamp_min(0)
        c = torch.stack([(f * h[..., yy:yy + L, x:x + L]).sum(1) for yy in range(3) for x in range(3)], 1)
        dd = torch.stack([b[..., yy:yy + L, x:x + L] for yy in range(3) for x in range(3)], 1)
        c = filt(c, 2).clamp_min(0)
        ag = (c.square() / (e[:, None] * dd).clamp_min(1e-12)).amax(1).clamp_max(1)
        bb = b[:, 1:-1, 1:-1]
        sh = torch.minimum(e, bb) * ag
        num, den = num + sh.sum((-2, -1)), den + (e + bb - sh).sum((-2, -1))
    return 100 * num / den.clamp_min(1e-12)


def new(q, y):
    """the best of the 9 small shifts is found without a gradient; only that one is computed again with it (the maximum passes its gradient to the winner alone, so nothing changes)"""
    B, k_ = len(y), len(y) // len(q)
    a1 = F.pad(q, (PAD,) * 4)
    with torch.no_grad():
        z = F.pad(y, (PAD + 3,) * 4)
        u, v = unit(a1.detach()), unit(z[:, 1:-1, 1:-1]).view(len(q), k_, L + 4, L + 4)
        k = torch.stack([(u[:, None] - v[..., 2 - yy:2 - yy + L, 2 - x:2 - x + L]).abs().sum((-2, -1)) for yy, x in SH], -1).view(B, -1).argmin(1)
        o = torch.tensor(SH, device=dev)[k]
        r = torch.arange(L + 2, device=dev)[None] + 2
        z = z[torch.arange(B, device=dev)[:, None, None], (r - o[:, :1])[:, :, None], (r - o[:, 1:])[:, None]]
    num = den = 0.
    for s in (1, 2, 4):
        f = fields(a1, s)                                             # [q, 4, L, L]
        e = filt(f.square().sum(1), 2).clamp_min(1e-12)[:, None]      # [q, 1, L, L]
        with torch.no_grad():
            h = fields(z, s).view(len(q), k_, 4, L + 2, L + 2)
            b = filt(h.square().sum(2), 2).clamp_min(0)               # [q, k, L + 2, L + 2]
            best = None
            for w in range(9):
                yy, x = divmod(w, 3)
                c = filt(torch.einsum('qcyx,qkcyx->qkyx', f.detach(), h[..., yy:yy + L, x:x + L]), 2).clamp_min(0)
                g = c.square() / (e.detach() * b[..., yy:yy + L, x:x + L]).clamp_min(1e-12)
                if best is None:
                    best, win = g, torch.zeros_like(g, dtype=torch.int8)
                else:
                    t = g > best
                    best, win = torch.where(t, g, best), torch.where(t, w, win)
        # gradient: c of the winner at every pixel = sum over shifts of mask * filt(...); written with the transposed filter through a custom function
        ag = Best.apply(f, e, h, b, win, best)
        bb = b[..., 1:-1, 1:-1]
        sh = torch.minimum(e.expand_as(bb), bb) * ag.clamp_max(1)
        num, den = num + sh.sum((-2, -1)), den + (e + bb - sh).sum((-2, -1))
    return (100 * num / den.clamp_min(1e-12)).view(-1)


class Best(torch.autograd.Function):
    """agreement at the best small shift; backward pass written out (the Gaussian filter is its own transpose)"""

    @staticmethod
    def forward(ctx, f, e, h, b, win, best):
        ctx.save_for_backward(f, e, h, b, win, best)
        return best

    @staticmethod
    def backward(ctx, g):
        f, e, h, b, win, best = ctx.saved_tensors
        g = torch.where(best > 1, 0., g)
        gf = torch.zeros_like(f)
        for w in range(9):
            yy, x = divmod(w, 3)
            bw = b[..., yy:yy + L, x:x + L]
            d = (e * bw).clamp_min(1e-12)
            m = (win == w) * g * 2 * (best * d).sqrt() / d               # d best / d c, c = sqrt(best * d)
            gf += torch.einsum('qkyx,qkcyx->qcyx', filt(m, 2), h[..., yy:yy + L, x:x + L])
        ge = -(g * best / e).sum(1, keepdim=True)
        return gf, ge, None, None, None, None


torch.manual_seed(0)
q0, y = torch.rand(24, 64, 64, device=dev) * .3 + .6 * bi[:24], bi[torch.randint(0, 4000, (384,), device=dev)]
R = {}
for name, fn in (('old', old), ('new', new)):
    for rep in range(12):
        if rep == 2:
            torch.cuda.synchronize()
            t = time.time()
        q = q0.clone().requires_grad_(True)
        o = fn(q, y)
        o.sum().backward()
    torch.cuda.synchronize()
    R[name] = o.detach(), q.grad
    print(f'{name}: {(time.time() - t) / 10 * 1000:.0f} ms per step, peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB', flush=True)
    torch.cuda.reset_peak_memory_stats()
a, b = R['old'], R['new']
print('largest difference of the scores', float((a[0] - b[0]).abs().max()), 'of the gradients, relative', float((a[1] - b[1]).norm() / a[1].norm()))
