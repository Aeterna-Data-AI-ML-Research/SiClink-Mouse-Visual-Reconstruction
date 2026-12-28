"""EXP260: belief from two sources. The drawing networks learned partly from real responses, so they may know something about the errors of the response model. Every practice image gets beta x its similarity to the network's drawing
(blurred, normalised) on top of its log evidence / temperature; then the drawing with the best expected score as in mbr.py.      usage: both.py <arguments of mbr.py> net=w0 betas=0,5,10,20 temps=1.25,2.5"""
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
import mbr as B
import ocfdiff
t0, dev, arg, m, d = time.time(), B.dev, B.arg, B.m, B.d
nets = arg.get('net', 'w0').split('+')
z = [torch.as_tensor(np.load(B.T / f'd_{m}_6_{t}.npz')['held'].astype('f4'), device=dev) for t in nets]
g = torch.exp(-.5 * (torch.arange(-6, 7, device=dev) / 1.5)**2)
g = g / g.sum()


def unit_(x):
    x = F.avg_pool2d(F.conv2d(F.conv2d(x[:, None].float(), g[None, None, :, None], padding=(6, 0)), g[None, None, None], padding=(0, 6)), 2).flatten(1)
    x = x - x.mean(1, keepdims=True)
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)


with torch.no_grad():
    P = torch.cat([unit_(B.bi[i:i + 4096]).half() for i in range(0, len(B.bi), 4096)])
    sim = sum((unit_(q).half() @ P.T).float() for q in z) / len(z)
    ok = (unit_(torch.as_tensor(B.truth, device=dev)) * unit_(z[0])).sum(1).mean()
print(f'{m} similarity to the drawing: true image {float(ok):.3f}, best of all practice images {float(sim.amax(1).mean()):.3f}, the likeliest one {float(sim.gather(1, B.ll.argmax(1)[:, None]).mean()):.3f}', flush=True)
base = None
for t in [float(x) for x in arg['temps'].split(',')]:
    for b in [float(x) for x in arg['betas'].split(',')]:
        torch.manual_seed(0)
        l = B.ll / t + b * sim
        x, e0, e1 = B.improve(l, z[0], 1.)
        o = ocfdiff.fast((x.cpu().numpy() * 255).round().astype('f4').clip(0, 255) / 255, B.truth)
        o1 = ocfdiff.fast(B.bi[l.argmax(1)].float().cpu().numpy(), B.truth)
        base = o if base is None else base
        print(f'{m} {"+".join(nets)} temperature {t:g}, weight of the drawing {b:g}: expected {e0:.1f} -> {e1:.1f}, best image {o1.mean():.2f}, drawing: official OCF {o.mean():.2f} +- {o.std() / len(o)**.5:.2f}, '
              f'against the first {(o - base).mean():+.2f} +- {(o - base).std() / len(o)**.5:.2f} | {time.time() - t0:.0f}s', flush=True)
