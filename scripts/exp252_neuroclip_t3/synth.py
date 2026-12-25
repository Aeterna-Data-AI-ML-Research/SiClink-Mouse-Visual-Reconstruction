"""EXP252: a small U-Net that turns a glyph posterior into the image with the highest expected OCF.

It never sees a true label: targets are drawn from the posterior itself, so training on the rows it is applied to leaks nothing.
Training uses a cheaper OCF (alignment by +-2 px shifts only, no rotation or warp). All reported scores use the full scorer.
  python synth.py train POSTNAME [--steps 2500] [--split inner|test]   posteriors post_{POSTNAME}_{mouse}_{0..3}.npy
  python synth.py eval POSTNAME                                        full OCF against the glyph-choice baseline, held-out trials
"""
import sys, time, argparse, math
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from nc import OUT, N, pictures
from functools import lru_cache
from scipy.ndimage import gaussian_filter1d, rotate
from ocf_table import score, pix
DEV = 'mps'; M = ('mice1', 'mice2'); PAD = 14; ANGLES = (0, -10, -5, 5, 10)


@lru_cache(maxsize=None)
def kernel(sigma, order):
    r = int(4 * sigma + .5); e = np.zeros(2 * r + 1, 'f4'); e[r] = 1
    return torch.tensor(gaussian_filter1d(e, sigma, order=order, mode='constant')[::-1].copy(), device=DEV)


@lru_cache(maxsize=None)
def rotated():
    """[glyph, angle, 80, 80] binary targets, nearest-neighbour rotations as in the scorer"""
    x = np.pad(pix, ((0, 0), (8, 8), (8, 8)))
    return torch.tensor(np.stack([x if a == 0 else rotate(x, a, axes=(1, 2), reshape=False, order=0) for a in ANGLES], 1).astype('u1'), device=DEV)


def filt(x, s, dy=0, dx=0):
    r = int(4 * s + .5); q = x.reshape(-1, 1, *x.shape[-2:]); a, b = kernel(s, dy), kernel(s, dx)
    return F.conv2d(F.conv2d(q, a[None, None, :, None], padding=(r, 0)), b[None, None, None], padding=(0, r)).reshape(x.shape)


def fields(x, s):
    xx, yy, xy = filt(x, s, 0, 2), filt(x, s, 2, 0), filt(x, s, 1, 1)
    return torch.stack((xx, .5 * (xx + yy) + xy, yy, .5 * (xx + yy) - xy), -3)


def unit(x):
    m = filt(x, 2); return m / m.sum((-2, -1), keepdim=True).clamp_min(1e-12)


SH = [(y, x) for y in range(-2, 3) for x in range(-2, 3)]


def fast_ocf(q, ids):
    """q [B, 64, 64] differentiable, ids [B, K] glyphs -> [B, K]; best of 5 rotations and 25 shifts by blurred mass, no warp"""
    B, K = ids.shape; p = F.pad(q, (PAD,) * 4); H = p.shape[-1]; A = len(ANGLES); W = H + 2; e = PAD + 3 - 8
    with torch.no_grad():
        t = F.pad(rotated()[ids.flatten()].float(), (e,) * 4); u = unit(p)[:, None, None].expand(-1, K, -1, -1, -1).reshape(B * K, 1, H, H); v = unit(t[..., 1:-1, 1:-1])      # [BK, A, H+4, H+4]
        k = torch.stack([(u - v[..., 2-y:2-y+H, 2-x:2-x+H]).abs().sum((-2, -1)) for y, x in SH], -1).flatten(1).argmin(1); r = torch.arange(B * K, device=q.device); t = t[r, k // len(SH)]
        o = torch.tensor(SH, device=q.device)[k % len(SH)]; g = torch.arange(W, device=q.device)[None] + 2
        w = t[r[:, None, None], (g - o[:, :1])[:, :, None], (g - o[:, 1:])[:, None]].reshape(B, K, W, W)
    num = den = 0.
    for s in (1, 2, 4):
        f = fields(p, s); a = filt(f.square().sum(1), 2).clamp_min(1e-12)[:, None]                                   # [B, 1, H, H]
        with torch.no_grad(): g = fields(w, s); b = filt(g.square().sum(2), 2).clamp_min(0)
        c = torch.stack([(f[:, None] * g[..., y:y+H, x:x+H]).sum(2) for y in range(3) for x in range(3)], 2)         # [B, K, 9, H, H]
        d = torch.stack([b[..., y:y+H, x:x+H] for y in range(3) for x in range(3)], 2)
        c = filt(c, 2).clamp_min(0); ag = (c.square() / (a[:, :, None] * d).clamp_min(1e-12)).amax(2).clamp_max(1)
        bb = b[..., 1:-1, 1:-1]; sh = torch.minimum(a, bb) * ag; num = num + sh.sum((-2, -1)); den = den + (a + bb - sh).sum((-2, -1))
    return 100 * num / den.clamp_min(1e-12)


class Basis:
    """expected pixel, orientation-field and edge maps of the training glyphs under a posterior"""
    def __init__(self, v2=False):
        g = torch.as_tensor(pix, device=DEV); self.g = g; m = [g[:, None]]; self.u = torch.as_tensor(np.load(OUT / 'table2.npy').astype('f4') / 100, device=DEV) if v2 else None
        with torch.no_grad():
            for s in (1, 2, 4):
                f = torch.cat([fields(g[i:i+256], s) for i in range(0, N, 256)]); e = filt(f.square().sum(1), 2).clamp_min(0).add(1e-8).sqrt()[:, None]
                m += [f / f.square().mean().sqrt(), e / e.square().mean().sqrt()]
        self.m = torch.cat(m, 1).flatten(1).half(); self.c = sum(x.shape[1] for x in m)

    def __call__(self, P):
        P = P / P.sum(1, keepdim=True); x = (P.half() @ self.m).float().reshape(len(P), self.c, 64, 64); e = x[:, :1]
        h = -(P * P.clamp_min(1e-9).log()).sum(1) / math.log(N); mx = P.amax(1)
        z = [x, e * (1 - e), h[:, None, None, None].expand_as(e), mx[:, None, None, None].expand_as(e)]
        if self.u is not None:                       # v2: also the best single glyph, its expected OCF, and the average of glyphs similar to it
            q = P @ self.u.T; b = q.argmax(1); w = P * self.u[b]**3; w = w / w.sum(1, keepdim=True); y = (w.half() @ self.m).float().reshape(len(P), self.c, 64, 64)
            z += [self.g[b][:, None], (4 * q.amax(1) - 1)[:, None, None, None].expand_as(e), y]
        return torch.cat(z, 1)


class Net(nn.Module):
    def __init__(self, c=19, w=(32, 56, 80), v2=False):
        super().__init__(); c = 37 if v2 else c; self.v2 = v2; blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.GELU())
        self.a, self.b, self.d = blk(c, w[0]), blk(w[0], w[1]), blk(w[1], w[2]); self.u1, self.u0 = blk(w[2] + w[1], w[1]), blk(w[1] + w[0], w[0])
        self.o = nn.Conv2d(w[0], 1, 3, padding=1); nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias); self.k = nn.Parameter(torch.tensor([3., -2.5, 3.] if v2 else [5., -2.]))

    def forward(self, x):
        up = lambda z: F.interpolate(z, scale_factor=2, mode='nearest')
        a = self.a(x); b = self.b(F.avg_pool2d(a, 2)); d = self.d(F.avg_pool2d(b, 2)); y = self.u0(torch.cat([up(self.u1(torch.cat([up(d), b], 1))), a], 1))
        return (self.o(y) + self.k[0] * x[:, :1] + self.k[1] + (self.k[2] * x[:, 19:20] if self.v2 else 0)).sigmoid()[:, 0]


def quant(z):
    return z + ((z * 255).round() / 255 - z).detach()


def posts(name):
    return np.concatenate([np.load(OUT / f'post_{n}_{m}_{j}.npy') for n in name.split('+') for m in M for j in range(4)])      # 'a+b' = both sets


def main():
    a = argparse.ArgumentParser(); a.add_argument('cmd'); a.add_argument('name'); a.add_argument('--steps', type=int, default=2500); a.add_argument('--bs', type=int, default=16); a.add_argument('--k', type=int, default=6)
    a.add_argument('--seed', type=int, default=0); a.add_argument('--lr', type=float, default=2e-3); a.add_argument('--v2', action='store_true'); a.add_argument('--ck', default='', help='apply or continue from the network trained on this posterior name'); a = a.parse_args(); P = posts(a.name); B = Basis(a.v2); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); net = Net(v2=a.v2).to(DEV); t0 = time.time()
    print(len(P), 'posteriors', sum(p.numel() for p in net.parameters()), 'parameters', flush=True); ck = OUT / f'synth_{a.name}_sd{a.seed}.pt'
    if a.ck: net.load_state_dict(torch.load(OUT / f'synth_{a.ck}_sd{a.seed}.pt', map_location=DEV))
    if a.cmd == 'train':
        opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.1); h = []; order = np.concatenate([rng.permutation(len(P)) for _ in range(a.steps * a.bs // len(P) + 1)])
        for i in range(a.steps):
            p = torch.as_tensor(P[order[i*a.bs:(i+1)*a.bs]].astype('f4'), device=DEV); t = torch.multinomial(p, a.k, replacement=True); v = fast_ocf(quant(net(B(p))), t); l = -v.mean()
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step(); sch.step(); h.append(v.detach().mean())
            if (i + 1) % 250 == 0 or i == 9: print('step', i + 1, 'expected fast OCF', round(float(torch.stack(h[-250:]).mean()), 3), f'{time.time()-t0:.0f}s', flush=True)
        torch.save(net.state_dict(), ck)
    if not a.ck or a.cmd == 'train': net.load_state_dict(torch.load(ck, map_location=DEV))
    net.eval()
    with torch.no_grad(): img = np.concatenate([(net(B(torch.as_tensor(P[i:i+64].astype('f4'), device=DEV))) * 255).round().byte().cpu().numpy() for i in range(0, len(P), 64)])
    np.savez(OUT / f'synth_{a.name}_sd{a.seed}.npz', images=img); print('saved', img.shape, 'mean ink', round(float(img.mean() / 255), 3), f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
