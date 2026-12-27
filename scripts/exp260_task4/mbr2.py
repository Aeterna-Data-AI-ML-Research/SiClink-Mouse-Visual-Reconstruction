"""EXP260: the drawing with the best EXPECTED score. For every shape: sample practice images from the posterior (response model with honest errors, exp(ll / temperature)), start from the drawing of a network
(or the best practice image) and change the pixels by gradient ascent on the mean differentiable OCF against the samples. No names or true images are used.
usage: mbr.py mouse enc images kinds start_tag [M=300] [shr=.5] [rep=5] [temp=1,2] [steps=60] [n=24] [lr=.15] [oof=1] [sim=0] [simk=1,2,3] [out=] [test=0] [full=0] [only=] [nu=0] [oracle=0] [infl=1]
oracle=1: the responses of the check characters are replaced by the model's own predictions plus the noise of rep trials, and the model error is set to zero: the score a PERFECT response model would reach. oracle=2: also without noise (1% left)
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
    if all(t in ('best', 'mean') or (T / f'd_{m}_6_{t}.npz').exists() for t in start.split('+')):
        break
    time.sleep(5)
torch.manual_seed(0)
lr, sim, oof = float(arg.get('lr', .15)), int(arg.get('sim', 0)), arg.get('oof', '1')
d = data(m, int(arg.get('rec', 6)), enc, M, shr, None, True if oof == '1' else oof)      # rec=7: recordings 1-4 together, 16 repeats (rep16.py)
p = np.load(T / f'{images}.npz')
img, kd = p['images'], np.array([float(x) for x in kinds.split(',')])
use = kd[p['kind']]
use[d['held']] = 0
if 'bad' in arg:                                                     # recombined images that contain a half of a scored character (folds.py)
    use[np.load(T / f"{arg['bad']}.npy")] = 0
w = np.flatnonzero(use > 0)
if 'states' in arg:                                                  # test=1 states=name: the samples of the belief were drawn before from a practice set too large for this computer (exp262_new/post.py)
    w = w[:2748]
lp = torch.as_tensor(np.log(use[w]).astype('f4'), device=dev)
if int(arg.get('prior', 0)):                                         # prior=1: the weights of the practice images are not flattened by the temperature: belief = weight x exp(evidence / temperature); one temperature only (EXP262)
    assert ',' not in arg['temp']
    lp = lp * float(arg['temp'])
oracle = int(arg.get('oracle', 0))
if oracle:
    if oracle == 2:
        rep = 2000
    d['H'] = d['H'] * 0
    d['Y'] = d['Y'].copy()
    d['Y'][d['held']] = d['P'][d['held']] + np.random.default_rng(0).normal(size=(len(d['held']), M)) * d['noise'] / rep**.5
if rep < d['K'] and not oracle:                                            # fewer repeats than there are: averages of the first ones (how the score grows with repeats)
    d['Y'] = d['Y'].copy()
    d['Y'][d['held']] = d['one'][d['held']][:, :rep].mean(1)
if 'infl' in arg:                                                    # the error of the response model counts infl times (with temperature 1): unlike one temperature this carries over to another number of repeats
    d['H'] = d['H'] * float(arg['infl'])**.5
if 'learned' in arg:                                                  # learn.py: error model improved for telling images apart
    z_ = np.load(T / f"learned_{m}.npz")
    d['H'] = z_['H']
    for k_ in ('P',):
        d[k_] = d[k_] * z_['scale']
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
if 'votes' in arg:                                                   # every model of the list has its own errors and its own belief; the drawing is made for the average of the beliefs (EXP262)
    assert not int(arg.get('test', 0)) and not sim and 'temp' in arg and ',' not in arg['temp']
    tv = float(arg['temp'])
    q_ = 0
    for v_ in arg['votes'].split(','):
        e_, o_ = v_.split(':')
        dv = data(m, 6, e_, M, shr, None, o_)
        Lv = np.linalg.cholesky(np.linalg.inv((dv['H'] @ dv['H'].T + np.diag(dv['noise']**2 / rep)).astype('f8')))
        gv = lambda x: torch.as_tensor((x @ Lv).astype('f4'), device=dev)
        Xv, Yv = gv(dv['P'][w]), gv(dv['Y'][dv['held']])
        q_ = q_ + torch.softmax((Yv @ Xv.T - .5 * (Xv**2).sum(1) + lp) / tv, 1) / len(arg['votes'].split(','))
    ll = tv * torch.log(q_.clamp_min(1e-30))
REG = arg.get('reg', '')                                             # reg=curved:.3  evidence of a regression from responses to images (regev.py), weight on the scale of the belief


def with_reg(l, q):
    if not REG:
        return l
    import regev
    out, f = l, regev.features(img, dev)
    for r in REG.split(','):
        name, a = r.split(':')
        out = out + float(arg['temp'].split(',')[0]) * regev.evidence(d['one'][:, :int(arg['regrep'])].mean(1) if 'regrep' in arg else d['Y'], np.setdiff1d(np.arange(2748), d['held']), q, f, w, name, a=float(a), dirs=w[p['kind'][w] <= 7]).to(dev)
    return out


ll0 = ll
ll = with_reg(ll, d['Y'][d['held']])
if 'net' in arg:                                                     # net=c2+c6:.7  evidence of the matching networks (clip6.py), average of the named ones, weight on the scale of the belief
    assert not int(arg.get('test', 0)) and enc[:2] in ('_E', '_Z')
    names, b_ = arg['net'].split(':')
    k_ = enc[2:] or '0'
    z_ = [np.load(T / f'ev_{u}_{m}_{k_}.npz') for u in names.split('+')]
    assert all((z['w'] == w).all() and (z['held'] == d['held']).all() for z in z_)
    j_ = int(np.argmin(np.abs(z_[0]['AS'] - float(b_))))
    q_ = float(z_[0]['AS'][j_]) * np.mean([z['q'][:, :len(w)] for z in z_], 0) - np.mean([z['fair'][j_, :len(w)] for z in z_], 0)
    ll = ll + float(arg['temp'].split(',')[0]) * torch.as_tensor(q_.astype('f4'), device=dev)
evd = (ll - ll0) / float(arg.get('temp', '1').split(',')[0])             # the extra evidence itself: it is not divided by the temperature
if 'only' in arg:                                                    # a quick test: every n-th check character
    j_ = np.arange(0, len(d['held']), abs(int(arg['only'])))         # only=-4: all but these (never used for choosing settings)
    j_ = j_ if int(arg['only']) > 0 else np.setdiff1d(np.arange(len(d['held'])), j_)
    d['held'], Y = d['held'][j_], Y[j_]
    ll, evd = ll[j_], evd[j_]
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


shifted = targets
FRESH = int(arg.get('fresh', 20))                                    # new samples, placed again, every so many steps
FULL = int(arg.get('full', 0))                                       # full=1: turned and bent as the official scorer does it (fullalign.py), 2: turned only, 0: shifts only
if FULL:
    import fullalign
    fields_of = lambda z, b, k: [(h, filt(h.square().sum(2), 2).clamp_min(0)) for h in (fields(z, s).view(b, k, 4, L_ + 2, L_ + 2) for s in (1, 2, 4))]

    def targets(q, y, part=int(arg.get('part', 256))):
        """as above, with the alignment of the official scorer; part = pairs at once"""
        with torch.no_grad():
            z = torch.cat([fullalign.place(q, y[:, a:a + max(1, part // len(q))], warp=FULL == 1)[0] for a in range(0, y.shape[1], max(1, part // len(q)))], 1)
            return fields_of(F.pad(z.reshape(-1, 80, 80), ((L_ + 2 - 80) // 2,) * 4), *y.shape[:2])

    if 'anchor' in arg:                                              # this share of the samples is only shifted: without it nothing pulls a drawing back that has drifted, because the bent samples follow it (EXP262)
        bent, SHARE = targets, float(arg['anchor'])

        def targets(q, y, all_bent=False):
            c = 0 if all_bent else round(SHARE * y.shape[1])
            if not c:
                return bent(q, y)
            return [tuple(torch.cat(x, 1) for x in zip(u, v)) for u, v in zip(shifted(q, y[:, :c]), bent(q, y[:, c:]))]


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


def improve(ll, s0, temp, states=None):
    """s0 [b, 64, 64] start, ll [b, images] -> improved drawings and the expected score before and after. Every 20 steps 64 new samples per shape are drawn and prepared; each step uses 16 (n) of them"""
    pr = torch.softmax(ll / temp, 1) if states is None else torch.ones(len(ll), states.shape[1], device=dev)      # states: samples of the search (chain.py) in place of the practice images
    out, first, last = [], 0, 0
    for a in range(0, len(s0), 24):
        z = torch.logit(s0[a:a + 24].clamp(.03, .97)).clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        e = []
        for i in range(steps):
            if i % FRESH == 0:
                k = torch.multinomial(pr[a:a + 24], 64, replacement=True)
                tg = targets(torch.sigmoid(z.detach()), bi[k].float().view(*k.shape, 64, 64) if states is None else (states[a:a + 24][torch.arange(len(k))[:, None], k.to(states.device)].to(dev) >= 128).float())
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


def several(ll, starts, temp, states=None):
    """improve() from every start; -> the best by expected score for every shape, mean expected score of the first start and of the choice, how often each start won"""
    if len(starts) == 1:
        x, a, b = improve(ll, starts[0], temp, states)
        return x, a, b, [len(ll)]
    k = torch.multinomial(torch.softmax(ll / temp, 1), 256, replacement=True) if states is None else torch.randint(0, states.shape[1], (len(ll), 256))
    pick = (lambda i: bi[k[i]].float()) if states is None else (lambda i: (states[i][torch.arange(len(k[i]))[:, None], k[i]].to(dev) >= 128).float())
    X_, V_ = [], []
    for s_ in starts:
        x = improve(ll, s_, temp, states)[0]
        with torch.no_grad():
            V_.append(torch.cat([score(x[a:a + 4], targets(x[a:a + 4], pick(slice(a, a + 4)).view(-1, 256, 64, 64), **(dict(all_bent=True) if 'anchor' in arg else {}))).mean(1) for a in range(0, len(x), 4)]))
        X_.append(x)
    V_, X_ = torch.stack(V_), torch.stack(X_)
    i = V_.argmax(0)
    return X_[i, torch.arange(len(ll), device=dev)], float(V_[0].mean()), float(V_.amax(0).mean()), torch.bincount(i, minlength=len(starts)).tolist()


def two(l, t):
    """mixt=.6,1.6: the belief as the average of two temperatures, .6 t and 1.6 t, instead of one (sharp where the response is clear, with broad tails); returned on the scale of temperature t"""
    if 'mixt' not in arg:
        return l
    return t * torch.log(sum(torch.softmax(l / (t * float(k)), 1) for k in arg['mixt'].split(',')).div(len(arg['mixt'].split(','))).clamp_min(1e-30))


class Drawn:
    """samples [shape, sample, 64, 64] kept as numbers of the different images, five times less memory"""
    device = torch.device('cpu')

    def __init__(s, U, idx):
        s.U, s.idx, s.shape = U, idx, (*idx.shape, 64, 64)

    def __len__(s):
        return len(s.idx)

    def __getitem__(s, i):
        return s.U[s.idx[i].long()] if isinstance(i, tuple) else Drawn(s.U, s.idx[i])


if __name__ == '__main__':
    best = lambda l: bi[l.argmax(1)].float() * .9 + .05
    mean = lambda l: torch.cat([(torch.softmax(q / float(arg['temp'].split(',')[0]), 1) @ bi.view(len(bi), -1).float()).view(-1, 64, 64) for q in l.split(32)]).pow(.5).clamp(.05, .95)      # start = mean of the believed images
    from_ = lambda t, key, l: mean(l) if t == 'mean' else best(l) if t == 'best' else torch.as_tensor(np.load(T / f'd_{m}_6_{t}.npz')[key].astype('f4'), device=dev)
    if int(arg.get('test', 0)):
        assert rep == 20
        temp = float(arg['temp'])
        Q = g(d['Q'])
        if 'states' in arg:
            zs = np.load(T / f"states_{arg['states']}_{m}.npz")
            assert float(zs['temp']) == temp and zs['idx'].shape[0] == 300
            U_ = zs['images']
            S_ = Drawn(torch.as_tensor(U_), torch.as_tensor(zs['idx']))
            top_ = (torch.as_tensor(U_[zs['best']], device=dev) >= 128).float() * .9 + .05
            z = [top_ if t == 'best' else from_(t, 'te', None) for t in start.split('+')]
            assert all(len(q) == 300 and bool(torch.isfinite(q).all()) for q in z)
            x, a, b, won = several(torch.zeros(300, 1, device=dev), z, temp, S_)
            x = (x * 255).round().byte().cpu().numpy()
            np.savez_compressed(T / f"final_{m}{arg.get('out', '')}.npz", images=x, start=(z[0].cpu().numpy() * 255).round().astype('u1'), best=zs['best_at'], top=zs['top'], ids=np.load(T / f'f_{m}_6.npz')['ids'])
            print(f'{m}: 300 real shapes, expected {a:.1f} -> {b:.1f} (by the model itself at temperature {temp}), starts chosen {won}, samples {S_.shape[1]} per shape, ink {x.mean() / 255:.3f} | {time.time() - t0:.0f}s')
            sys.exit()
        l = with_reg(belief(Q), d['Q'])
        if 'evfile' in arg:                                          # extra evidence of realev.py, on the scale of the belief
            l = l + temp * torch.as_tensor(np.load(T / f"evreal_{arg['evfile']}_{m}.npy", mmap_mode='r')[:, w], device=dev)
        l = two(l, temp)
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
    if 'only' in arg:
        s0 = [q if len(q) == len(ll) else q[j_] for q in s0]
    sets = [('check characters', ll, s0, truth)]
    r2 = ((Y - g(d['P'][d['held']]))**2).sum(1) / M
    rb = ((Y**2).sum(1) - 2 * (Y @ X.T - .5 * (X**2).sum(1)).amax(1)) / M
    print(f'{m} squared error per direction, 1 = as assumed: true image {r2.mean():.2f} (10% {r2.quantile(.1):.2f}, 90% {r2.quantile(.9):.2f}), best practice image {rb.mean():.2f}; OCF follows', flush=True)
    sim_y = {}
    if sim:
        rng = np.random.default_rng(1)
        NAME = 'known,font,recombined,strokes,variants,halves,thirds,strokes 2'.split(',')
        for q in [int(x) for x in arg.get('simk', '1,2,3').split(',')]:
            name, v = NAME[q] if q < 10 else str((p if 'names' in p.files else np.load(T / 'fampool.npz'))['names'][q - 10]), rng.choice(np.flatnonzero(p['kind'] == q), min(sim, int((p['kind'] == q).sum())), replace=False)          # the same shapes whatever the weights are
            x = g(d['P'][v]) + torch.randn(len(v), X.shape[1], device=dev, generator=torch.Generator(dev).manual_seed(q))
            l = belief(x)
            l[torch.as_tensor(v[:, None] == w[None], device=dev)] = -1e6
            sets.append((f'simulated {name}', l, [best(l)], (img[v] >= 128).astype('f4')))
            sim_y[f'simulated {name}'] = x
    for s_ in [int(q) for q in arg.get('mix', '').split(',') if q]:                  # mix=1,2,3: 100 simulated shapes of five kinds in unknown shares; weights fixed before, learned from the 100 responses (EM), or the true shares
        rng, kw = np.random.default_rng(100 + s_), torch.as_tensor(p['kind'][w], device=dev).long()
        there = np.unique(p['kind'][w])
        ks, sh = rng.choice(there[there > 0], 5, replace=False), rng.dirichlet(np.ones(5))
        v = np.array([rng.choice(np.flatnonzero(p['kind'] == q)) for q in rng.choice(ks, 100, p=sh)])
        x = g(d['P'][v]) + torch.randn(len(v), X.shape[1], device=dev, generator=torch.Generator(dev).manual_seed(s_))
        t = float(arg['temp'])
        e_ = (belief(x) - lp) / t
        e_[torch.as_tensor(v[:, None] == w[None], device=dev)] = -1e6
        nk = int(kw.max()) + 1
        cnt = torch.bincount(kw, minlength=nk).float()
        top = e_.amax(1, keepdim=True)
        ev = (torch.zeros(len(v), nk, device=dev).index_add_(1, kw, torch.exp(e_ - top)) / cnt.clamp_min(1)).clamp_min(1e-30)     # mean evidence of every kind
        p0 = torch.zeros(nk, device=dev).index_add_(0, kw, torch.exp(lp / t if int(arg.get('prior', 0)) else lp))
        p0 = p0 / p0.sum()
        q_ = p0.clone()
        for _ in range(300):
            r_ = ev * q_
            q_ = ((r_ / r_.sum(1, keepdim=True)).sum(0) + 10 * p0) / (len(v) + 10)                                             # the fixed weights count like 10 shapes
        tr = torch.as_tensor(np.bincount(p['kind'][v], minlength=nk) / len(v), device=dev).float()
        for how, q in (('fixed', p0), ('learned', q_), ('true', .98 * tr + .02 * p0)):
            sets.append((f'simulated mix {s_} {how} weights', t * (e_ + torch.log(q[kw] / cnt[kw])), [best(e_)], (img[v] >= 128).astype('f4')))
        print(f'mix {s_}: kinds {ks.tolist()} shares {np.round(sh, 2).tolist()} | learned {[round(float(q_[k]), 2) for k in ks]} | fixed {[round(float(p0[k]), 2) for k in ks]}', flush=True)
    keep, simulated = None, {}
    if 'chain' in arg:                                                 # chain=responder:rounds:walkers:cost[:temperature of the moves]  search around the best practice images (chain.py), one temperature
        import chain2 as chain
        from respond import Responder
        c_ = arg['chain'].split(':')
        resp, gray = Responder(c_[0], m, d, dev), torch.as_tensor(img[w])
        j_ = np.r_[0:50, len(w) - 50:len(w)]
        print(f'{m}: response model checked, largest difference to the stored predictions {float((resp(gray[j_]) - torch.as_tensor(d["P"][w[j_]], device=dev)).abs().max()):.3f}, spread {d["P"].std():.3f}', flush=True)
        Lt = torch.as_tensor(L.astype('f4'), device=dev)
    for name, l, s_, y_ in sets:
        res, says = [s_[0]], ['start']
        for t in temps:
            if 'chain' in arg:
                S_, V_, acc = chain.walk(l + (t - temps[0]) * evd if name == 'check characters' else l, Y if name == 'check characters' else sim_y[name], gray, lambda P: P @ Lt, resp, t, int(c_[1]), int(c_[2]), float(c_[3]), tmove=float(c_[4]) if len(c_) > 4 else None)
                x, a, b = improve(l, S_[torch.arange(len(l), device=dev), V_.argmax(1)].float() / 255 * .9 + .05, t, S_)
                won = f'search accepted {acc:.2f}'
            else:
                x, a, b, won = several(two(l + (t - temps[0]) * evd if name == 'check characters' else l, t), s_, t)
            res.append(x)
            says.append(f'temperature {t}: expected {a:.1f} -> {b:.1f}, starts chosen {won}')
        x = torch.stack(res).cpu().numpy()
        if keep is None:                                               # kept before scoring, in case the scorer cannot be read
            np.savez_compressed(T / f"d_{m}_6_{start}x{arg.get('out', '')}_all.npz", held=x, held_ids=d['held'], temps=temps)
        v = ocfdiff.fast((np.round(x * 255) / 255).astype('f4').clip(0, 1).reshape(-1, 64, 64), np.tile(y_, (len(x), 1, 1))).reshape(len(x), -1)
        for q, o in zip(says, v):
            print(f'{m} {start} {" ".join(sys.argv[6:])} | {name}, {q}: official OCF {o.mean():.2f} +- {o.std() / len(o)**.5:.2f}, against the start {(o - v[0]).mean():+.2f} +- {(o - v[0]).std() / len(o)**.5:.2f} | {time.time() - t0:.0f}s', flush=True)
        if name.startswith('simulated'):
            simulated[name.replace('/', ' ')] = v
        if keep is None:
            keep, first_scores = x[1], v                                  # official scores [start and temperatures, characters], for paired comparisons
    np.savez_compressed(T / f"d_{m}_6_{start}x{arg.get('out', '')}.npz", held=keep, held_ids=d['held'], scores=first_scores, temps=temps, **simulated)
