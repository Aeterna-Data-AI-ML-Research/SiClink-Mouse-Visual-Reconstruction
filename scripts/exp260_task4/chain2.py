"""chain.py with moves of a learned model of signs (glyphmodel.py) when the environment names one: GLYPH=name[:low:high:steps].
EXP262: a search around the best practice images. No practice set can hold every made-up sign; so for every shape a number of walkers start at images drawn from the belief over the practice set and move through NEW images:
a region is replaced by the same region of another walker or of another plausible practice image, the image is shifted, stretched or turned a little, a stroke is added, a region is wiped. Each new image is shown to the response model (respond.py)
and accepted or not by the Metropolis rule at the temperature of the belief, so the walkers stay honest samples: no image is preferred because it was searched for longer. Every accepted change costs `lam` nats (new images are a priori less likely than practice images).
Changes only, no names, no true images. usage: walk(l, y, bi_gray, X, white, responder, temp, rounds, walkers, lam)"""
import os
import numpy as np
import torch
from torch.nn import functional as F


def affine(x, shift, stretch, turn):
    """x [n, 64, 64] in 0..1, moved by up to shift pixels, stretched by up to `stretch`, turned by up to `turn` degrees"""
    n, dev = len(x), x.device
    r = lambda k: torch.rand(n, k, device=dev) * 2 - 1
    s, a, t = (1 + stretch * r(2)), r(1)[:, 0] * turn * np.pi / 180, r(2) * shift / 32
    c, i = torch.cos(a), torch.sin(a)
    M = torch.stack([torch.stack([c / s[:, 0], -i / s[:, 0], t[:, 0]], 1), torch.stack([i / s[:, 1], c / s[:, 1], t[:, 1]], 1)], 1)
    return F.grid_sample(x[:, None], F.affine_grid(M, (n, 1, 64, 64), align_corners=False), align_corners=False)[:, 0]


def region(n, dev):
    """random regions [n, 64, 64], 0/1: half planes, boxes"""
    u = torch.arange(64, device=dev).float()
    yy, xx = u[None, :, None], u[None, None, :]
    r = lambda lo, hi: (torch.rand(n, device=dev) * (hi - lo) + lo)[:, None, None]
    a = (torch.randint(0, 8, (n,), device=dev) * np.pi / 4)[:, None, None] + r(-.1, .1)
    half = (xx - 32) * torch.cos(a) + (yy - 32) * torch.sin(a) > r(-16, 16)
    h, w = r(10, 44), r(10, 44)
    cy, cx = r(10, 54), r(10, 54)
    box = ((yy - cy).abs() < h / 2) & ((xx - cx).abs() < w / 2)
    return torch.where(torch.rand(n, device=dev)[:, None, None] < .5, half, box).float()


def stroke(n, dev):
    """one random stroke per image, 0..1"""
    u = torch.arange(64, device=dev).float()
    p = torch.stack(torch.meshgrid(u, u, indexing='ij'), -1)[None]
    a = torch.rand(n, 2, device=dev) * 52 + 6
    g = torch.where(torch.rand(n, device=dev) < .62, torch.randint(0, 2, (n,), device=dev) * 90. + torch.randn(n, device=dev) * 2, torch.rand(n, device=dev) * 180) * np.pi / 180
    v = torch.stack([torch.sin(g), torch.cos(g)], 1)
    L, w = torch.rand(n, device=dev) * 40 + 8, torch.rand(n, device=dev) * 1.3 + 1.3
    q = p - a[:, None, None]
    t = (q * v[:, None, None]).sum(-1).clamp_min(0).minimum(L[:, None, None])
    dist = (q - t[..., None] * v[:, None, None]).norm(dim=-1)
    x = (w[:, None, None] + .5 - dist).clamp(0, 1)
    x[:, :4], x[:, 60:], x[:, :, :4], x[:, :, 60:] = 0, 0, 0, 0
    return x


@torch.no_grad()
def walk(l, y, gray, white, respond, temp, rounds=24, walkers=64, lam=1., part=16, seed=0, log=None, tmove=None):
    """l [shape, image] belief over the practice images gray [image, 64, 64] u1, y [shape, 300] whitened responses, white(P) = whitened predictions
    -> walkers' images [shape, walkers, 64, 64] u1, their belief values, share accepted"""
    dev = y.device
    torch.manual_seed(seed)
    out, val, acc = [], [], []
    G_ = os.environ.get('GLYPH', '').split(':')
    if G_[0]:
        from glyphmodel import Move
        mv, lo, hi, st = Move(G_[0], str(dev).split(':')[0]), *(float(q) for q in (G_[1:] + ['.25', '.75', '8'])[:3])
    for a in range(0, len(l), part):
        b = l[a:a + part]
        n, Y = len(b), y[a:a + part].repeat_interleave(walkers, 0)
        fit = lambda x: (lambda P: (Y * P).sum(1) - .5 * (P**2).sum(1))(white(respond((x * 255).round())))
        k = torch.multinomial(torch.softmax(b / temp, 1), walkers, replacement=True)
        wide = torch.softmax(b / (3 * temp), 1)
        x = gray[k.flatten().cpu()].to(dev).float() / 255                      # [n * walkers, 64, 64]
        base = b.gather(1, k).flatten()
        cur = fit(x)
        base = base - cur                                              # prior and extra evidence of the start image stay with the walker
        for r in range(rounds):
            m = len(x)
            if G_[0]:
                z = mv(x, torch.rand(m, device=dev) * (hi - lo) + lo, int(st))
                new = fit(z)
                ok = (torch.rand(m, device=dev).log() < (new - cur) / (tmove or temp))
                x, cur = torch.where(ok[:, None, None], z, x), torch.where(ok, new, cur)
                acc.append(float(ok.float().mean()))
                continue
            u = torch.rand(m, device=dev)
            mate = (torch.arange(m, device=dev) // walkers) * walkers + torch.randint(0, walkers, (m,), device=dev)
            o = gray[torch.multinomial(wide, walkers, replacement=True).flatten().cpu()].to(dev).float() / 255
            other = torch.where((torch.rand(m, device=dev) < .5)[:, None, None], x[mate], o)
            other = torch.where((torch.rand(m, device=dev) < .5)[:, None, None], affine(other, 4, .15, 3), other)
            g = region(m, dev)
            z = torch.where((u < .5)[:, None, None], x * (1 - g) + other * g, x)
            z = torch.where(((u >= .5) & (u < .7))[:, None, None], affine(x, 2.5, .08, 4), z)
            moved = affine(x, 4, .12, 4)
            z = torch.where(((u >= .7) & (u < .8))[:, None, None], x * (1 - g) + moved * g, z)
            z = torch.where(((u >= .8) & (u < .9))[:, None, None], torch.maximum(x, stroke(m, dev)), z)
            z = torch.where((u >= .9)[:, None, None], x * (1 - g), z)
            ink = (z >= .5).float().mean((1, 2))
            new = fit(z)
            ok = (torch.rand(m, device=dev).log() < (new - cur - lam) / (tmove or temp)) & (ink > .015) & (ink < .5)
            x, cur = torch.where(ok[:, None, None], z, x), torch.where(ok, new, cur)
            base = base - lam * ok
            acc.append(float(ok.float().mean()))
        out.append((x * 255).round().byte().view(n, walkers, 64, 64))
        val.append((cur + base).view(n, walkers))
        if log:
            log(f'{a + n} of {len(l)} shapes, accepted {np.mean(acc[-rounds:]):.2f}')
    return torch.cat(out), torch.cat(val), float(np.mean(acc))
