"""EXP262: a small diffusion model of what a sign looks like, and moves with it for the search around the best practice images (idea of GLM 5.4, Gemini 3 Flash and Gemini "Neon"; the move itself is ours).
train (rented machine): glyphmodel.py train images weights minutes [skip=30,31,32,33] [out=glyph]      images = practice set, weights = one weight per kind; the 343 check characters and the kinds of skip are left out
sample:                 glyphmodel.py sample glyph      64 pictures for a look -> show_glyph.npy
Move: a picture x is mixed with noise up to level t and cleaned up again by the model with fresh noise in every step. This is a draw from p(new picture | noisy picture), so the walk leaves the model's own distribution of signs unchanged,
and accepting with exp((fit of the new - fit of the old) / temperature) gives samples of sign model times response model. No list and no made-up moves are needed. Only practice pictures (public fonts, our own drawings) and training pictures are used."""
import gc
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
T = Path('/tmp/siclink260')


class Res(nn.Module):
    def __init__(s, a, b, e):
        super().__init__()
        s.n1, s.c1, s.n2, s.c2, s.e, s.k = nn.GroupNorm(16, a), nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(16, b), nn.Conv2d(b, b, 3, padding=1), nn.Linear(e, 2 * b), nn.Conv2d(a, b, 1) if a != b else nn.Identity()
        nn.init.zeros_(s.c2.weight), nn.init.zeros_(s.c2.bias)

    def forward(s, x, e):
        g, o = s.e(e)[..., None, None].chunk(2, 1)
        return s.k(x) + s.c2(F.silu(s.n2(s.c1(F.silu(s.n1(x)))) * (1 + g) + o))


class Att(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.n, s.q, s.o = nn.GroupNorm(16, d), nn.Conv2d(d, 3 * d, 1), nn.Conv2d(d, d, 1)
        nn.init.zeros_(s.o.weight), nn.init.zeros_(s.o.bias)

    def forward(s, x):
        b, d, h, w = x.shape
        q, k, v = s.q(s.n(x)).view(b, 3, 4, d // 4, h * w).transpose(-1, -2).unbind(1)
        return x + s.o(F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(b, d, h, w))


class Net(nn.Module):
    def __init__(s, c=48, m=(1, 2, 4)):
        super().__init__()
        e = 4 * c
        s.c, s.e = c, nn.Sequential(nn.Linear(c, e), nn.SiLU(), nn.Linear(e, e), nn.SiLU())
        s.i, d = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(4, c, 3, padding=1)), c          # 2 x 2 pixels at a time: several times faster
        s.d, s.u, k = nn.ModuleList(), nn.ModuleList(), [c]
        for i, q in enumerate(m):
            for _ in range(2):
                s.d.append(nn.ModuleList([Res(d, c * q, e), Att(c * q) if i > 0 else nn.Identity()]))
                d = c * q
                k.append(d)
            if i < len(m) - 1:
                s.d.append(nn.ModuleList([nn.Conv2d(d, d, 3, 2, 1), None]))
                k.append(d)
        s.m1, s.ma, s.m2 = Res(d, d, e), Att(d), Res(d, d, e)
        for i, q in reversed(list(enumerate(m))):
            for r in range(3):
                s.u.append(nn.ModuleList([Res(d + k.pop(), c * q, e), Att(c * q) if i > 0 else nn.Identity(), nn.Conv2d(c * q, c * q, 3, padding=1) if r == 2 and i else None]))
                d = c * q
        s.o = nn.Sequential(nn.GroupNorm(16, d), nn.SiLU(), nn.Conv2d(d, 4, 3, padding=1), nn.PixelShuffle(2))

    def forward(s, x, t):
        f = torch.exp(-math.log(1000) * torch.arange(s.c // 2, device=x.device) / (s.c // 2)) * t[:, None] * 1000
        e = s.e(torch.cat([f.sin(), f.cos()], 1))
        x = s.i(x)
        k = [x]
        for a, b in s.d:
            x = a(x) if b is None else b(a(x, e))
            k.append(x)
        x = s.m2(s.ma(s.m1(x, e)), e)
        for a, b, c in s.u:
            x = b(a(torch.cat([x, k.pop()], 1), e))
            if c is not None:
                x = c(F.interpolate(x, scale_factor=2))
        return s.o(x)


def level(t):
    """share of picture and of noise at t in 0..1 (cosine)"""
    return torch.cos(t * math.pi / 2), torch.sin(t * math.pi / 2)


class Move:
    def __init__(s, name, dev):
        z = torch.load(T / f'{name}.pt', map_location=dev)
        s.n = Net().to(dev).eval()
        s.n.load_state_dict(z)
        s.n = s.n.to(memory_format=torch.channels_last)
        s.dev = dev

    @torch.no_grad()
    def clean(s, z, t0, steps, bs=1536):
        """z [n, 64, 64] at noise level t0 [n] -> a picture drawn from p(picture | z), values 0..1"""
        out = []
        for i in range(0, len(z), bs):
            x, t = z[i:i + bs][:, None], t0[i:i + bs]
            for k in range(steps):
                a, b = level(t)
                a, b = a[:, None, None, None], b[:, None, None, None]
                with torch.autocast(s.dev, dtype=torch.float16, enabled=s.dev == 'cuda'):
                    v = s.n(x.to(memory_format=torch.channels_last), t).float()
                x0 = (a * x - b * v).clamp(-1, 1)
                r = t * (steps - k - 1) / (steps - k)
                if k == steps - 1:
                    x = x0
                    break
                c, d = level(r)
                c, d = c[:, None, None, None], d[:, None, None, None]
                # the exact step back given x0: q(x_r | x_t, x0)
                g = a / c
                var = (1 - (g * d / b)**2).clamp_min(0)
                mean = c * x0 + g * d**2 / b**2 * (x - a * x0)
                x = mean + d * var.sqrt() * torch.randn_like(x)
                t = r
            out.append(x[:, 0] / 2 + .5)
        return torch.cat(out)

    def __call__(s, x, t, steps=8):
        """x [n, 64, 64] in 0..1, t [n] noise levels"""
        a, b = level(t)
        y = x * 2 - 1
        return s.clean(a[:, None, None] * y + b[:, None, None] * torch.randn_like(y), t, steps)


if __name__ == '__main__':
    arg, dev, t0 = dict(a.split('=') for a in sys.argv[3 if sys.argv[1] == 'sample' else 5:]), 'cuda', time.time()
    if sys.argv[1] == 'sample':
        torch.manual_seed(0)
        x = Move(sys.argv[2], dev).clean(torch.randn(64, 64, 64, device=dev), torch.full((64,), .98, device=dev), 40)
        np.save(T / f'show_{sys.argv[2]}.npy', (x * 255).round().byte().cpu().numpy())
        sys.exit()
    p = np.load(T / f'{sys.argv[2]}.npz')
    w, kd = np.array([float(x) for x in sys.argv[3].split(',')])[p['kind']], p['kind']
    w[np.isin(kd, [int(x) for x in arg.get('skip', '').split(',') if x])] = 0
    w[np.random.default_rng(9).permutation(2748)[:343]] = 0                        # the check characters (as in dec.py)
    k = np.flatnonzero(w)
    X, w = torch.as_tensor(p['images'][k], device=dev), torch.as_tensor(w[k], device=dev, dtype=torch.float)
    n = Net().to(dev).to(memory_format=torch.channels_last)
    if (T / f"{arg.get('out', 'glyph')}.pt").exists():                               # goes on from a run that was cut off
        n.load_state_dict(torch.load(T / f"{arg.get('out', 'glyph')}.pt", map_location=dev))
    ema = {a: b.detach().clone() for a, b in n.state_dict().items()}
    o = torch.optim.AdamW(n.parameters(), lr=4e-4, betas=(.9, .99), weight_decay=.01, fused=True)
    sc, run, end, i, e = torch.amp.GradScaler('cuda'), torch.compile(n), float(sys.argv[4]) * 60, 0, []
    print(f'{len(X)} pictures, {sum(q.numel() for q in n.parameters()) / 1e6:.1f}M parameters', flush=True)
    cut = torch.multinomial(w, 2000000, replacement=True)
    while time.time() - t0 < end:
        h = (time.time() - t0) / end
        for g in o.param_groups:
            g['lr'] = 4e-4 * min(1, (i + 1) / 500) * (.02 + .98 * .5 * (1 + math.cos(math.pi * h)))
        x = X[cut[torch.randint(0, len(cut), (256,), device=dev)]].float() / 127.5 - 1
        j = torch.randint(-1, 2, (2,)).tolist()
        x = torch.roll(x, j, (1, 2))[:, None]                                      # a pixel of play, the hosts' centring is kept otherwise
        t = torch.rand(len(x), device=dev) * .98 + .01
        a, b = level(t)
        a, b, z = a[:, None, None, None], b[:, None, None, None], torch.randn_like(x)
        with torch.autocast('cuda', dtype=torch.float16):
            l = F.mse_loss(run((a * x + b * z).to(memory_format=torch.channels_last), t).float(), a * z - b * x)
        o.zero_grad(set_to_none=True)
        sc.scale(l).backward()
        sc.unscale_(o)
        nn.utils.clip_grad_norm_(n.parameters(), 1.)
        sc.step(o)
        sc.update()
        i += 1
        with torch.no_grad():
            f = min(.9995, i / (i + 100))
            for a_, b_ in n.state_dict().items():
                ema[a_].lerp_(b_, 1 - f)
        e.append(l.detach().clone())
        del l, x, z
        if i % int(arg.get('gc', 25)) == 0:
            gc.collect()                                                          # torch.compile keeps old steps alive in reference cycles: memory grew by 9 MB per step
        if i in (100, 200, 400, 800):
            print(f'{i} steps, {torch.cuda.memory_allocated() / 1e9:.2f} GB in use | {time.time() - t0:.0f}s', flush=True)
        if i % 1000 == 0:
            print(f'{i} steps, error {torch.stack(e[-1000:]).mean():.4f} | {time.time() - t0:.0f}s', flush=True)
            torch.save(ema, T / f"{arg.get('out', 'glyph')}.pt")
    torch.save(ema, T / f"{arg.get('out', 'glyph')}.pt")
    print(f'{i} steps, error {torch.stack(e[-500:]).mean():.4f}, saved | {time.time() - t0:.0f}s', flush=True)
