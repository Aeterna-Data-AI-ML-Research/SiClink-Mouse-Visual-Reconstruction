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


def fast_ocf(q, y):
    """as in dec2.py, every q [b, 64, 64] against its own n samples y [b * n, 64, 64]; the fields of q are computed once"""
    B, k_ = len(y), len(y) // len(q)
    many = lambda x: x[:, None].expand(-1, k_, *x.shape[1:]).reshape(B, *x.shape[1:])
    a1 = F.pad(q, (PAD,) * 4)
    a_ = many(a1.detach())
    H = a_.shape[-1]
    with torch.no_grad():
        z = F.pad(y, (PAD + 3,) * 4)
        u, v = unit(a_), unit(z[:, 1:-1, 1:-1])
        k = torch.stack([(u - v[:, 2 - yy:2 - yy + H, 2 - x:2 - x + H]).abs().sum((-2, -1)) for yy, x in SH], -1).argmin(1)
        o = torch.tensor(SH, device=dev)[k]
        r = torch.arange(H + 2, device=dev)[None] + 2
        z = z[torch.arange(B, device=dev)[:, None, None], (r - o[:, :1])[:, :, None], (r - o[:, 1:])[:, None]]
    num = den = 0.
    for s in (1, 2, 4):
        f = fields(a1, s)
        e = many(filt(f.square().sum(1), 2).clamp_min(1e-12))
        f = many(f)
        with torch.no_grad():
            h = fields(z, s)
            b = filt(h.square().sum(1), 2).clamp_min(0)
        c = torch.stack([(f * h[..., yy:yy + H, x:x + H]).sum(1) for yy in range(3) for x in range(3)], 1)
        dd = torch.stack([b[..., yy:yy + H, x:x + H] for yy in range(3) for x in range(3)], 1)
        c = filt(c, 2).clamp_min(0)
        ag = (c.square() / (e[:, None] * dd).clamp_min(1e-12)).amax(1).clamp_max(1)
        bb = b[:, 1:-1, 1:-1]
        sh = torch.minimum(e, bb) * ag
        num, den = num + sh.sum((-2, -1)), den + (e + bb - sh).sum((-2, -1))
    return 100 * num / den.clamp_min(1e-12)


def improve(ll, s0, temp):
    """s0 [b, 64, 64] start, ll [b, images] -> improved drawings and the expected score before and after"""
    pr = torch.softmax(ll / temp, 1)
    z = torch.logit(s0.clamp(.03, .97)).clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    e = []
    for i in range(steps):
        k = torch.multinomial(pr, n, replacement=True)                       # new samples in every step
        tot = 0
        for a in range(0, len(z), 24):
            o = fast_ocf(torch.sigmoid(z[a:a + 24]), bi[k[a:a + 24]].float().reshape(-1, 64, 64))
            (-o.sum() / n).backward()
            tot += float(o.detach().sum()) / n / len(z)
        opt.step()
        opt.zero_grad(set_to_none=True)
        for h in opt.param_groups:
            h['lr'] = lr * (1 - i / steps) + .02
        e.append(tot)
    return torch.sigmoid(z).detach(), e[0], np.mean(e[-3:])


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
            V_.append(torch.cat([fast_ocf(x[a:a + 2], bi[k[a:a + 2]].float().reshape(-1, 64, 64)).view(-1, 256).mean(1) for a in range(0, len(x), 2)]))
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
