"""EXP260: other visual parts for core.py, with the same outputs (fine maps 32 x 32, coarse maps 16 x 16) and the same readouts.
rot: every filter is learned once and used in 8 directions (as in Ecker et al. 2019 for V1), directly on the pixels: few free numbers, no Gabor filters given.
plain: ordinary residual network on the pixels with group normalisation and energy units (squares), no Gabor filters."""
import math
import torch
from torch import nn
from torch.nn import functional as F
R = 8


class Turn(nn.Module):
    """convolution whose filters are used in 8 directions; input channels i x (1 or 8), output channels o x 8 (the 8 directions of one filter are neighbours)"""

    def __init__(self, i, o, k, lift=False):
        super().__init__()
        self.i, self.o, self.k, self.lift = i, o, k, lift
        self.w = nn.Parameter(torch.randn(o, i, 1 if lift else R, k, k) / math.sqrt(i * (1 if lift else R) * k * k * .6))
        g = torch.linspace(-1, 1, k)
        yy, xx = torch.meshgrid(g, g, indexing='ij')
        self.register_buffer('mask', (yy**2 + xx**2 <= 1.15).float())
        a = torch.arange(R) * 2 * math.pi / R
        th = torch.stack([torch.stack([a.cos(), -a.sin(), 0 * a], 1), torch.stack([a.sin(), a.cos(), 0 * a], 1)], 1)
        self.register_buffer('grid', F.affine_grid(th, (R, 1, k, k), align_corners=True))

    def forward(self, x):
        w, k, t = self.w * self.mask, self.k, self.w.shape[2]
        z = w.reshape(1, -1, k, k).expand(R, -1, -1, -1)
        z = F.grid_sample(z, self.grid, align_corners=True).view(R, self.o, self.i, t, k, k)
        if not self.lift:
            z = torch.stack([z[r].roll(r, 2) for r in range(R)])
        z = (z * self.mask).permute(1, 0, 2, 3, 4, 5).reshape(self.o * R, self.i * t, k, k)
        return F.conv2d(x, z, padding=k // 2)


class Norm(nn.Module):
    """batch normalisation shared by the 8 directions"""

    def __init__(self, o):
        super().__init__()
        self.o, self.b = o, nn.BatchNorm2d(o)

    def forward(self, x):
        n, _, h, w = x.shape
        return self.b(x.view(n, self.o, R * h, w)).view(n, -1, h, w)


class Rot(nn.Module):
    def __init__(self, fc=64, cc=128, base=12):
        super().__init__()
        f, c = fc // R, cc // R
        self.lift = Turn(1, base, 11, True)
        self.n0, self.c1, self.n1 = Norm(base), Turn(base, f, 5), Norm(f)
        self.r1, self.m1 = Turn(f, f, 5), Norm(f)
        self.c2, self.n2 = Turn(f, c, 5), Norm(c)
        self.r2, self.m2 = Turn(c, c, 5), Norm(c)
        self.r3, self.m3 = Turn(c, c, 5), Norm(c)

    def forward(self, x):
        x = F.elu(self.n0(self.lift(x)))
        x = F.avg_pool2d(F.elu(self.n1(self.c1(x))), 2)
        a = x + F.elu(self.m1(self.r1(x)))
        y = F.avg_pool2d(F.elu(self.n2(self.c2(a))), 2)
        y = y + F.elu(self.m2(self.r2(y)))
        y = y + F.elu(self.m3(self.r3(y)))
        return a, y.flatten(2)


class Plain(nn.Module):
    def __init__(self, fc=64, cc=128):
        super().__init__()
        g = lambda o: nn.GroupNorm(8, o)
        self.lift = nn.Conv2d(1, 64, 11, padding=5, bias=False)                     # half of them in pairs (energy), half rectified
        self.g0, self.c1, self.g1 = g(96), nn.Conv2d(96, fc, 5, padding=2), g(fc)
        self.r1, self.g2 = nn.Conv2d(fc, fc, 3, padding=1), g(fc)
        self.c2, self.g3 = nn.Conv2d(fc, cc, 5, padding=2), g(cc)
        self.r2, self.g4 = nn.Conv2d(cc, cc, 3, padding=1), g(cc)
        self.r3, self.g5 = nn.Conv2d(cc, cc, 3, padding=2, dilation=2), g(cc)

    def forward(self, x):
        x = self.lift(x)
        a, b = x[:, :32], x[:, 32:]
        x = self.g0(torch.cat([(b[:, :16].square() + b[:, 16:].square() + 1e-4).sqrt(), a.clamp_min(0), (-a).clamp_min(0), F.avg_pool2d(b[:, :16].abs(), 5, 1, 2)], 1))
        x = F.avg_pool2d(F.gelu(self.g1(self.c1(x))), 2)
        a = x + F.gelu(self.g2(self.r1(x)))
        y = F.avg_pool2d(F.gelu(self.g3(self.c2(a))), 2)
        y = y + F.gelu(self.g4(self.r2(y)))
        y = y + F.gelu(self.g5(self.r3(y)))
        return a, y.flatten(2)


class Mean(nn.Module):
    """instead of the Gabor filters: only the scale of the pixels"""
    out_ch = 1

    def forward(self, x):
        return (x - .19) / .37


class Sens(nn.Module):
    """starts from the core of the 'generalization model' of sinzlab/sensorium (MIT licence, see sens.py): four layers on the pixels, trained on 54,569 neurons of other mice with natural images; one more step to the coarse maps is new"""

    def __init__(self, fc=64, cc=128):
        super().__init__()
        self.pre = nn.ModuleList()
        for i in range(4):
            c = [nn.Conv2d(1, 64, 9, bias=False)] if i == 0 else [nn.Conv2d(64, 64, 1, bias=False), nn.Conv2d(64, 64, 7, padding=3, groups=64, bias=False), nn.Conv2d(64, 64, 1, bias=False)]
            self.pre.append(nn.Sequential(*c, nn.BatchNorm2d(64), nn.ELU()))
        self.f, self.nf = nn.Conv2d(64, fc, 1), nn.GroupNorm(8, fc)
        self.c, self.nc = nn.Conv2d(64, cc, 3, padding=1), nn.GroupNorm(8, cc)
        self.r, self.nr = nn.Conv2d(cc, cc, 3, padding=1), nn.GroupNorm(8, cc)

    def load(self, file):
        w = torch.load(file, map_location='cpu', weights_only=True)
        for i, q in enumerate(self.pre):
            k = f'core.features.layer{i}.'
            for c, n in zip(q, ('conv',) if i == 0 else ('ds_conv.in_depth_conv', 'ds_conv.spatial_conv', 'ds_conv.out_depth_conv')):
                c.weight.data.copy_(w[f'{k}{n}.weight'])
            q[-2].load_state_dict({n: w[f'{k}norm.{n}'] for n in q[-2].state_dict()})
        return self

    def forward(self, x):
        x = F.pad(((x * .37 + .19) * 255 - 113) / 60, (4,) * 4, value=-113 / 60)
        for q in self.pre:
            x = q(x)
        x = F.avg_pool2d(x, 2)
        a = F.gelu(self.nf(self.f(x)))
        y = F.gelu(self.nc(self.c(F.avg_pool2d(x, 2))))
        y = y + F.gelu(self.nr(self.r(y)))
        return a, y.flatten(2)


def build(kind, fc, cc):
    return {'rot': Rot, 'plain': Plain, 'sens': Sens}[kind](fc, cc)


def kind(state):
    """which visual part a saved model has"""
    return 'sens' if 'core.pre.0.0.weight' in state else 'rot' if 'core.lift.w' in state else 'plain' if 'core.lift.weight' in state else ''


class Dist(nn.Module):
    """the Gabor filters plus two smooth maps: distance to the nearest ink and to the nearest background (soft minimum, reach about 12 pixels)"""

    def __init__(self, fe, tau=1.5, r=12):
        super().__init__()
        self.fe, self.out_ch, self.tau, self.r = fe, fe.out_ch + 2, tau, r
        g = torch.arange(-r, r + 1).float()
        self.register_buffer('w', torch.exp(-(g[:, None]**2 + g[None]**2).sqrt() / tau)[None, None])

    def forward(self, x):
        d = lambda z: -self.tau * torch.log(F.conv2d(F.pad(z, (self.r,) * 4, mode='replicate'), self.w).clamp_min(math.exp(-self.r / self.tau))) / 5
        return torch.cat([self.fe(x), d(x.clamp(0, 1)), d(1 - x.clamp(0, 1))], 1)
