"""EXP263: Task 3, mouse 2, fifth readout test: do trials differ in how much of the character's signal they carry?
s_t = y.delta_true / |delta_true|^2 = share of the predicted difference that trial t shows. Noise alone gives it the spread 1/|delta_true|. More spread = trials of different quality.
1. spread of s_t against noise; 2. what goes with it (activity of the trial, size of its rest); 3. evidence that allows for it: every place's score is averaged over s ~ N(mu, sig^2):
   log p = (mu/sig^2 + B)^2 / (2 (A + 1/sig^2)) - mu^2 / (2 sig^2) - 1/2 log(1 + sig^2 A),  B = y.delta_i, A = |delta_i|^2, against the plain s B - s^2 A / 2
4. weight of the network's own score that depends on the trial: a_t = exp(w0 + w . covariates), covariates never look at the true place.
Fitted on three recordings, judged on the fourth.                     usage: dumpfit5.py dir tag[,tag2]"""
import sys
import math
import numpy as np
import torch
from pathlib import Path
D, tags, m, G = Path(sys.argv[1]), sys.argv[2].split(','), 'mice2', 2748
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
REC = []
for j in range(1, 5):
    r = {}
    for t in tags:
        z = np.load(D / f'dump_{t}_{m}_{j}.npz')
        true = torch.as_tensor((z['gap'] % G) == z['hid'][:, None])
        ok = true.any(1)
        lam0 = torch.as_tensor(z['lam'].astype('f4')).flatten(2)[ok].to(dev)
        n0 = torch.as_tensor(z['N'].astype('f4')).flatten(1)[ok].to(dev)
        lam, x = 2 * (lam0 + .375).sqrt(), 2 * (n0 + .375).sqrt()
        c = lam.mean(1, keepdim=True)
        ll = torch.as_tensor(z['ll'].astype('f4'))[ok].to(dev)
        d, y = lam - c, x - c[:, 0]
        cov = torch.stack([n0.sum(1).log(), lam0.mean(1).sum(1).log(), (y**2).mean(1), (d**2).sum(2).mean(1).log(), ll.std(1).log(), (ll.topk(2, 1)[0][:, 0] - ll.topk(2, 1)[0][:, 1]).clamp_min(.01).log(), n0.view(len(n0), 5, 78).sum(2).std(1).log()], 1)
        r[t] = dict(B=torch.einsum('nf,npf->np', y, d), A=(d**2).sum(2), ll=ll - ll.mean(1, keepdim=True), cov=cov)
    r['true'] = true[ok].to(dev)
    REC.append(r)
names = ['spikes of the trial', 'spikes expected', 'size of the rest', 'size of the differences', 'spread of ll', 'lead of ll', 'change within the trial']
judge = lambda s, t: torch.logsumexp(s.masked_fill(~t, -1e9), 1) - torch.logsumexp(s, 1)


def run(name, model, p0):
    """model(p, r) -> score"""
    out, ps = [], []
    for h in range(4):
        tr = [REC[i] for i in range(4) if i != h]
        p = torch.tensor(p0, device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([p], max_iter=80, line_search_fn='strong_wolfe')
        def f():
            opt.zero_grad(); l = -torch.cat([judge(model(p, r), r['true']) for r in tr]).mean() + 1e-3 * ((p - torch.tensor(p0, device=dev))**2).sum(); l.backward(); return l
        opt.step(f)
        with torch.no_grad():
            s, t = model(p, REC[h]), REC[h]['true']
            out.append([float(t[torch.arange(len(s)), s.argmax(1)].float().mean()), float(judge(s, t).mean()) / math.log(2)])
        ps.append(p.detach().cpu().numpy())
    v = np.array(out)
    print(f'   {name:34s} named right {v[:, 0].mean():.4f} ({" ".join(f"{a:.3f}" for a in v[:, 0])})   bits {v[:, 1].mean():+.3f} ({" ".join(f"{a:+.2f}" for a in v[:, 1])})   ' + ' '.join(f'{a:+.2f}' for a in np.mean(ps, 0)), flush=True)


def marg(mu, ls, B, A):
    iv = torch.exp(-2 * ls)
    return (mu * iv + B)**2 / (2 * (A + iv)) - mu**2 * iv / 2 - .5 * torch.log1p(A / iv)


for t in tags:
    pick = lambda r, k: r[t][k][torch.arange(len(r['true'])), r['true'].float().argmax(1)]
    B, A = torch.cat([pick(r, 'B') for r in REC]), torch.cat([pick(r, 'A') for r in REC])
    s = B / A
    mu = float(B.sum() / A.sum())
    z = (B - mu * A) / A.sqrt()
    print(f'{t}: share shown by a trial: mean {mu:.2f}; spread of (y.d - mean) in units of noise {float(z.std()):.2f} (1 = all trials alike); 10 / 25 / 50 / 75 / 90% of s: ' + ' / '.join(f'{float(q):.2f}' for q in torch.quantile(s, torch.tensor([.1, .25, .5, .75, .9], device=dev))))
    extra = float(((B - mu * A)**2 - A).sum() / (A**2).sum())
    print(f'      true spread of s between trials: {max(extra, 0)**.5:.2f}')
    CV = torch.cat([r[t]['cov'] for r in REC]); CV = (CV - CV.mean(0)) / CV.std(0)
    print('      goes with: ' + ', '.join(f'{n} {float(torch.corrcoef(torch.stack([z, CV[:, i]]))[0, 1]):+.2f}' for i, n in enumerate(names)), flush=True)
    M_, S_ = torch.cat([r[t]['cov'] for r in REC]).mean(0), torch.cat([r[t]['cov'] for r in REC]).std(0)
    zc = lambda r: (r[t]['cov'] - M_) / S_
    run(f'{t} s B - s2 A/2', lambda p, r: p[0].exp() * (p[1] * r[t]['B'] - p[1]**2 * r[t]['A'] / 2), [0., .7])
    run(f'{t} averaged over s', lambda p, r: p[0].exp() * marg(p[1], p[2], r[t]['B'], r[t]['A']), [0., .7, -1.])
    run(f'{t} ll', lambda p, r: p[0].exp() * r[t]['ll'], [-1.])
    run(f'{t} ll + A', lambda p, r: p[0].exp() * r[t]['ll'] + p[1] * r[t]['A'], [-1., 0.])
    run(f'{t} ll + averaged over s', lambda p, r: p[0].exp() * r[t]['ll'] + p[1] * r[t]['A'] + p[2] * marg(p[3], p[4], r[t]['B'], r[t]['A']), [-1., 0., .1, .7, -1.])
    run(f'{t} weight by trial', lambda p, r: (p[0] + zc(r) @ p[2:]).exp()[:, None] * (r[t]['ll'] + p[1] * r[t]['A']), [-1., .1] + [0.] * len(names))
    for i, n in enumerate(names):
        run(f'{t}   only by {n}', lambda p, r: (p[0] + zc(r)[:, i] * p[2]).exp()[:, None] * (r[t]['ll'] + p[1] * r[t]['A']), [-1., .1, 0.])
