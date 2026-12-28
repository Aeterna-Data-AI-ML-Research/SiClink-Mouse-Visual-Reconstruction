"""EXP260: a search beyond the practice set. For every shape new images are made from the ones that explain its response best (moved, stretched, thicker or thinner; a part replaced by the same part of another good image; a part moved),
the vision models predict the response to each, and the drawing uses practice images and new images together. The new images lie where the response already points, so each costs pen nats (their share in the set says nothing about how common they are).
No true image or name is used in the search; the 343 check characters are only scored.     usage: refine.py <the arguments of mbr.py> cores=u1,u2,u3,u4 rounds=3 per=128 pt=4 pens=0,4,8      (one start tag, first temperature)"""
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
import mbr as B
import ocfdiff
from resp import make
t0, dev, arg, m, d = time.time(), B.dev, B.arg, B.m, B.d
rounds, per, pt, temp = int(arg.get('rounds', 3)), int(arg.get('per', 128)), float(arg.get('pt', 4)), float(arg.get('temp', '2').split(',')[0])
pens = [float(x) for x in arg.get('pens', '0,4,8').split(',')]
pred = make(arg.get('cores', 'u1,u2,u3,u4').split(','), 0)
lin, off, L = (torch.as_tensor(np.asarray(x, 'f4'), device=dev) for x in (d['lin'], d['off'], B.L))
with torch.no_grad():
    v = B.w[:256]
    a = pred(B.img[v])[m]
    print(f'{m} check of the prediction function: largest difference {float((a.cpu().numpy() - np.load(B.T / f"e_{m}_6{B.enc}.npz")["pred"][v]).__abs__().max()):.4f}, spread {float(a.std()):.3f} | {time.time() - t0:.0f}s', flush=True)
pool = torch.as_tensor(B.img[B.w], device=dev)
torch.manual_seed(1)


def variants(a, b):
    """a, b: images [n, 64, 64] in 0..1 (parent, another good image) -> one new image for each"""
    n = len(a)
    u = lambda lo, hi, k=n: lo + (hi - lo) * torch.rand(k, device=dev)

    def warp(x, big):
        th = torch.zeros(n, 2, 3, device=dev)
        th[:, 0, 0], th[:, 1, 1] = 1 / u(1 - .1 * big, 1 + .08 * big), 1 / u(1 - .1 * big, 1 + .08 * big)
        th[:, 0, 1], th[:, 1, 0], th[:, 0, 2], th[:, 1, 2] = u(-.04, .04), u(-.04, .04), u(-.09, .09), u(-.09, .09)
        return F.grid_sample(x[:, None], F.affine_grid(th, (n, 1, 64, 64), align_corners=False), align_corners=False)[:, 0]
    g = torch.arange(64, device=dev).float()
    cy, cx, hy, hx = u(8, 56), u(8, 56), u(6, 26), u(6, 26)
    box = (((g[None] - cy[:, None]).abs() < hy[:, None])[:, :, None] & ((g[None] - cx[:, None]).abs() < hx[:, None])[:, None]).float()
    aw, bw, z = warp(a, 1.), warp(b, .6), F.avg_pool2d(a[:, None], 3, 1, 1)[:, 0]
    t = u(-1, 1)[:, None, None]
    fat = torch.where(t > 0, (a + 1.2 * t * z).clamp(0, 1), ((a + .9 * t * (1 - z)).clamp(0, 1) * 1.15).clamp(0, 1))
    k = torch.rand(n, device=dev)[:, None, None]
    return torch.where(k < .2, aw, torch.where(k < .3, fat, torch.where(k < .55, a * (1 - box) + bw * box, torch.where(k < .7, torch.maximum(a, bw * box), torch.where(k < .9, a * (1 - box) + aw * box, a * (1 - box))))))


def search(name, Y, ll0, xt):
    S = len(Y)
    own, own_ll = torch.zeros(S, 0, 64, 64, dtype=torch.uint8, device=dev), torch.zeros(S, 0, device=dev)
    true = (Y * xt).sum(1) - .5 * (xt**2).sum(1)
    with torch.no_grad():
        for r in range(rounds):
            l = torch.cat([ll0, own_ll], 1)
            i, j = (torch.multinomial(torch.softmax(l / q, 1), per, replacement=True) for q in (pt, 3 * pt))
            new, nl = [], []
            for a in range(0, S, 8):
                row = torch.arange(a, min(a + 8, S), device=dev)[:, None]

                def take(k):
                    x = pool[k.clamp_max(len(pool) - 1)]
                    return torch.where((k >= len(pool))[..., None, None], own[row, (k - len(pool)).clamp_min(0)], x) if own.shape[1] else x
                pa, pb = take(i[a:a + 8]), take(j[a:a + 8])
                q = pa.shape[0]
                x = (variants(pa.reshape(-1, 64, 64).float() / 255, pb.reshape(-1, 64, 64).float() / 255) * 255).round().byte()
                p = (torch.cat([pred(x[c:c + 512])[m] for c in range(0, len(x), 512)]) @ lin + off) @ L
                p = p.view(q, per, -1)
                nl.append(torch.einsum('qd,qkd->qk', Y[a:a + 8], p) - .5 * (p**2).sum(2))
                new.append(x.view(q, per, 64, 64))
            own, own_ll = torch.cat([own, torch.cat(new)], 1), torch.cat([own_ll, torch.cat(nl)], 1)
            print(f'{m} {name} round {r + 1}: log evidence of the true image {float(true.mean()):.1f}, best practice image {float((ll0 - B.lp).amax(1).mean()):.1f}, best new image {float(own_ll.amax(1).mean()):.1f} (above the true one in {float((own_ll.amax(1) > true).float().mean()):.0%}) | {time.time() - t0:.0f}s', flush=True)
    return own, own_ll


def evaluate(name, Y, ll0, xt, truth, s0):
    S = len(Y)
    own, own_ll = search(name, Y, ll0, xt)
    n0 = len(bi0)
    B.bi = torch.cat([bi0, (own.reshape(-1, 64, 64) >= 128).to(bi0.dtype)])
    sc = lambda x: ocfdiff.fast((x.cpu().numpy() * 255).round().astype('f4').clip(0, 255) / 255, truth)
    base = None
    for pen in [None] + pens:
        l = ll0
        if pen is not None:
            e = torch.full((S, own.shape[0] * own.shape[1]), -1e9, device=dev)
            r = torch.arange(S, device=dev)[:, None] * own.shape[1] + torch.arange(own.shape[1], device=dev)[None]
            l = torch.cat([ll0, e.scatter(1, r, own_ll - pen)], 1)
        torch.manual_seed(0)
        x, a, b = B.improve(l, s0, temp)
        pr = torch.softmax(l / temp, 1)
        o, o1 = sc(x), sc(B.bi[l.argmax(1)].float())
        base = o if base is None else base
        print(f'{m} {name} {" ".join(sys.argv[6:])} | {"practice images only" if pen is None else f"with new images, cost {pen:g}"}: expected {a:.1f} -> {b:.1f}, share of new images {float(pr[:, n0:].sum(1).mean()):.2f}; best image {o1.mean():.2f}, '
              f'drawing: official OCF {o.mean():.2f} +- {o.std() / len(o)**.5:.2f}, against practice images only {(o - base).mean():+.2f} +- {(o - base).std() / len(o)**.5:.2f} | {time.time() - t0:.0f}s', flush=True)

bi0 = B.bi
start = lambda l: bi0[l.argmax(1)].float() * .9 + .05
if int(arg.get('check', 1)):
    evaluate('check characters', B.Y, B.ll, B.g(d['P'][d['held']]), B.truth, start(B.ll) if B.start == 'best' else torch.as_tensor(np.load(B.T / f'd_{m}_6_{B.start}.npz')['held'].astype('f4'), device=dev))
if B.sim:
    rng = np.random.default_rng(1)
    NAME = 'known,font,recombined,strokes,variants,halves,thirds,strokes 2'.split(',')
    for q in [int(x) for x in arg.get('simk', '3').split(',')]:
        v = rng.choice(np.flatnonzero(B.p['kind'] == q), B.sim, replace=False)
        xt = B.g(d['P'][v])
        y = xt + torch.randn(xt.shape, device=dev, generator=torch.Generator(dev).manual_seed(q))
        l = B.belief(y)
        l[torch.as_tensor(v[:, None] == B.w[None], device=dev)] = -1e6
        evaluate(f'simulated {NAME[q]}', y, l, xt, (B.img[v] >= 128).astype('f4'), start(l))
