"""EXP260: the drawing with the best EXPECTED score. For every shape: sample practice images from the posterior (response model with honest errors, exp(ll / temperature)), start from the drawing of a network
(or the best practice image) and change the pixels by gradient ascent on the mean differentiable OCF against the samples. No names or true images are used.
usage: mbr.py mouse enc images kinds start_tag [M=300] [shr=.5] [rep=5] [temp=1,2] [steps=60] [n=24] [lr=.15] [oof=1] [sim=0] [simk=1,2,3] [out=] [test=0] [nu=0]
nu > 0: errors with heavy tails (Student t with nu degrees of freedom): a shape whose response fits no practice image well gets a flatter belief by itself
start_tag=w0+z0+best: several starts, every shape keeps the drawing with the best expected score (256 samples, the same for all). start_tag=best: no network. sim=80: also 80 font characters, recombined shapes and stroke shapes each with simulated responses (their own image is not among the samples), started from the best practice image
test=1: draws the 300 real shapes (rep=20, start = the network's drawings 'te' made by dec2.py load=1; nothing is scored) -> final_{mouse}.npz: images u1, claim. Only on this computer, never on a rented one
writes d_{mouse}_6_{start_tag}x{out}.npz (held, for the first temperature)"""
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit
from dec import T, data
dev, t0 = ('cuda' if torch.cuda.is_available() else 'mps'), time.time()
m, enc, images, kinds, start = sys.argv[1:6]
arg = dict(a.split('=') for a in sys.argv[6:])
M, shr, rep, steps, n = int(arg.get('M', 300)), float(arg.get('shr', .5)), int(arg.get('rep', 5)), int(arg.get('steps', 60)), int(arg.get('n', 24))
for _ in range(240):                                                   # the network may still be in training
    if all(t == 'best' or (T / f'd_{m}_6_{t}.npz').exists() for t in start.split('+')):
        break
    time.sleep(5)
torch.manual_seed(0)
lr, sim, oof = float(arg.get('lr', .15)), int(arg.get('sim', 0)), arg.get('oof', '1')
d = data(m, 6, enc, M, shr, None, True if oof == '1' else oof)
p = np.load(T / f'{images}.npz')
img, kd = p['images'], np.array([float(x) for x in kinds.split(',')])
use = kd[p['kind']]
use[d['held']] = 0
w = np.flatnonzero(use > 0)
lp = torch.as_tensor(np.log(use[w]).astype('f4'), device=dev)
L = np.linalg.cholesky(np.linalg.inv((d['H'] @ d['H'].T + np.diag(d['noise']**2 / rep)).astype('f8')))
g = lambda x: torch.as_tensor((x @ L).astype('f4'), device=dev)
X, Y = g(d['P'][w]), g(d['Y'][d['held']])
bi = torch.as_tensor((img[w] >= 128).astype('u1'), device=dev)
nu = float(arg.get('nu', 0))


def belief(y):
    """log posterior [shape, practice image], up to a constant"""
    l = y @ X.T - .5 * (X**2).sum(1)
    if nu:
        r2 = ((y**2).sum(1, keepdim=True) - 2 * l).clamp_min(0)
        l = -.5 * (nu + M) * torch.log1p(r2 / nu)
    return l + lp


ll = belief(Y)
truth = (img[d['held']] >= 128).astype('f4')


L_ = 64 + 2 * PAD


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
            bw = b[..., yy:yy + L_, x:x + L_]
            d = (e * bw).clamp_min(1e-12)
            m = (win == w) * g * 2 * (best * d).sqrt() / d               # d best / d c, c = sqrt(best * d)
            gf += torch.einsum('qkyx,qkcyx->qcyx', filt(m, 2), h[..., yy:yy + L_, x:x + L_])
        ge = -(g * best / e).sum(1, keepdim=True)
        return gf, ge, None, None, None, None


def targets(q, y):
    """samples y [b, k, 64, 64], each moved to its best place for the drawing q [b, 64, 64], and their fields: list over the scales of (h [b, k, 4, L + 2, L + 2], energy)"""
    with torch.no_grad():
        n_, k_ = y.shape[:2]
        z = F.pad(y.reshape(-1, 64, 64), (PAD + 3,) * 4)
        u, v = unit(F.pad(q, (PAD,) * 4)), unit(z[:, 1:-1, 1:-1]).view(n_, k_, L_ + 4, L_ + 4)
        k = torch.stack([(u[:, None] - v[..., 2 - yy:2 - yy + L_, 2 - x:2 - x + L_]).abs().sum((-2, -1)) for yy, x in SH], -1).view(n_ * k_, -1).argmin(1)
        o = torch.tensor(SH, device=dev)[k]
        r = torch.arange(L_ + 2, device=dev)[None] + 2
        z = z[torch.arange(len(z), device=dev)[:, None, None], (r - o[:, :1])[:, :, None], (r - o[:, 1:])[:, None]]
        out = []
        for s in (1, 2, 4):
            h = fields(z, s).view(n_, k_, 4, L_ + 2, L_ + 2)
            out.append((h, filt(h.square().sum(2), 2).clamp_min(0)))
    return out


def score(q, tg, i=None):
    """differentiable OCF of the drawings q [b, 64, 64] against their samples, [b, k]; i [b, n]: only these samples. The best of the 9 small shifts is found without a gradient (class Best)"""
    a1, num, den = F.pad(q, (PAD,) * 4), 0., 0.
    j = torch.arange(len(q), device=dev)[:, None]
    for s, (h, b) in zip((1, 2, 4), tg):
        if i is not None:
            h, b = h[j, i], b[j, i]
        f = fields(a1, s)
        e = filt(f.square().sum(1), 2).clamp_min(1e-12)[:, None]
        with torch.no_grad():
            top = None
            for w_ in range(9):
                yy, x = divmod(w_, 3)
                c = filt(torch.einsum('qcyx,qkcyx->qkyx', f.detach(), h[..., yy:yy + L_, x:x + L_]), 2).clamp_min(0)
                g_ = c.square() / (e.detach() * b[..., yy:yy + L_, x:x + L_]).clamp_min(1e-12)
                if top is None:
                    top, win = g_, torch.zeros_like(g_, dtype=torch.int8)
                else:
                    t = g_ > top
                    top, win = torch.where(t, g_, top), torch.where(t, w_, win)
        ag = Best.apply(f, e, h, b, win, top)
        bb = b[..., 1:-1, 1:-1]
        sh = torch.minimum(e.expand_as(bb), bb) * ag.clamp_max(1)
        num, den = num + sh.sum((-2, -1)), den + (e + bb - sh).sum((-2, -1))
    return 100 * num / den.clamp_min(1e-12)


def improve(ll, s0, temp):
    """s0 [b, 64, 64] start, ll [b, images] -> improved drawings and the expected score before and after. Every 20 steps 64 new samples per shape are drawn and prepared; each step uses 16 (n) of them"""
    pr = torch.softmax(ll / temp, 1)
    out, first, last = [], 0, 0
    for a in range(0, len(s0), 24):
        z = torch.logit(s0[a:a + 24].clamp(.03, .97)).clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        e = []
        for i in range(steps):
            if i % 20 == 0:
                k = torch.multinomial(pr[a:a + 24], 64, replacement=True)
                tg = targets(torch.sigmoid(z.detach()), bi[k].float().view(*k.shape, 64, 64))
            o = score(torch.sigmoid(z), tg, torch.rand(len(z), 64, device=dev).argsort(1)[:, :n]).mean(1)
            opt.zero_grad(set_to_none=True)
            (-o.sum()).backward()
            opt.step()
            for h in opt.param_groups:
                h['lr'] = lr * (1 - i / steps) + .02
            if i == 0 or i >= steps - 5:
                e.append(float(o.detach().sum()))
        out.append(torch.sigmoid(z).detach())
        first, last = first + e[0] / len(s0), last + np.mean(e[1:]) / len(s0)
    return torch.cat(out), first, last


def several(ll, starts, temp):
    """improve() from every start; -> the best by expected score for every shape, mean expected score of the first start and of the choice, how often each start won"""
    if len(starts) == 1:
        x, a, b = improve(ll, starts[0], temp)
        return x, a, b, [len(ll)]
    k = torch.multinomial(torch.softmax(ll / temp, 1), 256, replacement=True)
    X_, V_ = [], []
    for s_ in starts:
        x = improve(ll, s_, temp)[0]
        with torch.no_grad():
            V_.append(torch.cat([score(x[a:a + 4], targets(x[a:a + 4], bi[k[a:a + 4]].float().view(-1, 256, 64, 64))).mean(1) for a in range(0, len(x), 4)]))
        X_.append(x)
    V_, X_ = torch.stack(V_), torch.stack(X_)
    i = V_.argmax(0)
    return X_[i, torch.arange(len(ll), device=dev)], float(V_[0].mean()), float(V_.amax(0).mean()), torch.bincount(i, minlength=len(starts)).tolist()


if __name__ == '__main__':
    best = lambda l: bi[l.argmax(1)].float() * .9 + .05
    from_ = lambda t, key, l: best(l) if t == 'best' else torch.as_tensor(np.load(T / f'd_{m}_6_{t}.npz')[key].astype('f4'), device=dev)
    if int(arg.get('test', 0)):
        assert rep == 20
        temp = float(arg['temp'])
        Q = g(d['Q'])
        l = belief(Q)
        z = [from_(t, 'te', l) for t in start.split('+')]
        assert all(len(q) == len(Q) == 300 and bool(torch.isfinite(q).all()) for q in z)
        x, a, b, won = several(l, z, temp)
        z = z[0].cpu().numpy()
        x = (x * 255).round().byte().cpu().numpy()
        q = torch.softmax(l / temp, 1)
        k = p['kind'][w][q.argmax(1).cpu().numpy()]
        np.savez_compressed(T / f"final_{m}{arg.get('out', '')}.npz", images=x, start=(z * 255).round().astype('u1'), best=w[q.argmax(1).cpu().numpy()], top=q.amax(1).cpu().numpy(), ids=np.load(T / f'f_{m}_6.npz')['ids'])
        print(f'{m}: 300 real shapes, expected {a:.1f} -> {b:.1f} (by the model itself at temperature {temp}), starts chosen {won}; kinds of the likeliest practice image {np.bincount(k).tolist()}, mean certainty {float(q.amax(1).mean()):.2f}, ink {x.mean() / 255:.3f} | {time.time() - t0:.0f}s')
        sys.exit()
    temps = [float(x) for x in arg.get('temp', '1,2').split(',')]
    s0 = [from_(t, 'held', ll) for t in start.split('+')]
    sets = [('check characters', ll, s0, truth)]
    r2 = ((Y - g(d['P'][d['held']]))**2).sum(1) / M
    rb = ((Y**2).sum(1) - 2 * (Y @ X.T - .5 * (X**2).sum(1)).amax(1)) / M
    print(f'{m} squared error per direction, 1 = as assumed: true image {r2.mean():.2f} (10% {r2.quantile(.1):.2f}, 90% {r2.quantile(.9):.2f}), best practice image {rb.mean():.2f}; OCF follows', flush=True)
    if sim:
        rng = np.random.default_rng(1)
        NAME = 'known,font,recombined,strokes,variants,halves,thirds,strokes 2'.split(',')
        for q in [int(x) for x in arg.get('simk', '1,2,3').split(',')]:
            name, v = NAME[q], rng.choice(np.flatnonzero(p['kind'] == q), sim, replace=False)          # the same shapes whatever the weights are
            x = g(d['P'][v]) + torch.randn(sim, X.shape[1], device=dev, generator=torch.Generator(dev).manual_seed(q))
            l = belief(x)
            l[torch.as_tensor(v[:, None] == w[None], device=dev)] = -1e6
            sets.append((f'simulated {name}', l, [best(l)], (img[v] >= 128).astype('f4')))
    keep = None
    for name, l, s_, y_ in sets:
        res, says = [s_[0]], ['start']
        for t in temps:
            x, a, b, won = several(l, s_, t)
            res.append(x)
            says.append(f'temperature {t}: expected {a:.1f} -> {b:.1f}, starts chosen {won}')
        x = torch.stack(res).cpu().numpy()
        v = ocfdiff.fast((np.round(x * 255) / 255).astype('f4').clip(0, 1).reshape(-1, 64, 64), np.tile(y_, (len(x), 1, 1))).reshape(len(x), -1)
        for q, o in zip(says, v):
            print(f'{m} {start} {" ".join(sys.argv[6:])} | {name}, {q}: official OCF {o.mean():.2f} +- {o.std() / len(o)**.5:.2f}, against the start {(o - v[0]).mean():+.2f} +- {(o - v[0]).std() / len(o)**.5:.2f} | {time.time() - t0:.0f}s', flush=True)
        if keep is None:
            keep = x[1]
    np.savez_compressed(T / f"d_{m}_6_{start}x{arg.get('out', '')}.npz", held=keep, held_ids=d['held'])
