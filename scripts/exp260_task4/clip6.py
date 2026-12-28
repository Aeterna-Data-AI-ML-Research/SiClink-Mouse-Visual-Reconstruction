"""EXP262: a network that matches measured responses and images (contrastive), as extra evidence for Task 4. It learns from real responses of training characters only; part k of the characters is scored by networks that never saw it.
Response: average of 1 to 5 random repeats, whitened, first 400 directions of the repeatable response -> small network -> 256 numbers. Image: contour energy (300 components) and the honest prediction of the response model -> small network -> 256 numbers.
Loss: find the shown character among ALL training characters of the fold, both ways. Negatives are training characters only, so the network cannot learn 'looks like a training character'.
Five networks per part, each without another fifth of the training characters; the responses to that fifth give the fair correction (regev.py): every image loses log mean exp(a x evidence) over them.
writes /tmp/siclink260/ev_{tag}_{mouse}_{part}.npz: q [scored, practice + scored], fair [weights, practice + scored], AS, w, held; prints rank and similarity as belief11.py and the control with wrong responses
usage: clip6.py mouse [tag=c0] [parts=0-7] [steps=1200] [drop=.4] [wd=.05] [dim=256] [hid=1024] [lr=.001] [model=1] [mix=.5]"""
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import regev
from dec import T, data
m, dev, t0 = sys.argv[1], 'cuda', time.time()
arg = dict(a.split('=') for a in sys.argv[2:])
tag, steps, drop, wd, dim, hid, lr = arg.get('tag', 'c0'), int(arg.get('steps', 1200)), float(arg.get('drop', .4)), float(arg.get('wd', .05)), int(arg.get('dim', 256)), int(arg.get('hid', 1024)), float(arg.get('lr', .001))
use_model, mix = int(arg.get('model', 1)), float(arg.get('mix', .5))
a_, b_ = (arg.get('parts', '0-7') + '-' + arg.get('parts', '0-7')).split('-')[:2]
AS = (.1, .2, .3, .45, .7, 1.)
SOFT, BETA, SHIFT = float(arg.get('soft', 0)), float(arg.get('beta', 20)), int(arg.get('shift', 0))      # soft: share of the target that goes to similar characters (contour maps), beta: how similar; shift=1: also images moved by one pixel
t1 = 2.5 if m == 'mice1' else 1.5
SUF, OLD = arg.get('suf', ''), [float(x) for x in arg.get('kinds', '1,1,1,.5,0,0,0,0,0,0').split(',')]      # pool=poolv kinds=... suf=V: the wide practice set (rep16v.py)
p = np.load(T / f"{arg.get('pool', 'pool')}.npz")
img, kind = p['images'], p['kind']
f = regev.features(img, dev)
maps = F.normalize(f[:, :2048], dim=1)
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
REC = int(arg.get('rec', 6))
moved = [f[:2748]] + ([regev.features(np.roll(img[:2748], v, (1, 2)), dev) for v in ((1, 0), (-1, 0), (0, 1), (0, -1))] if SHIFT else [])
mc = F.normalize(maps[:2748] - maps[:2748].mean(0), dim=1)
tr_all = np.load(T / f'f_{m}_{REC}.npz')['tr'].astype('f4')


class Side(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.lin = nn.Linear(n, dim)
        s.net = nn.Sequential(nn.Dropout(drop), nn.Linear(n, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, dim))
        nn.init.zeros_(s.net[-1].weight)
        nn.init.zeros_(s.net[-1].bias)

    def forward(s, x):
        return s.lin(F.dropout(x, drop / 2, s.training)) + s.net(x)


class Match(nn.Module):
    def __init__(s, a, b):
        super().__init__()
        s.y, s.x = Side(a), Side(b)
        s.t, s.bias = nn.Parameter(torch.tensor(2.)), nn.Linear(dim, 1)

    def emb(s, x):
        return F.normalize(s.x(x), dim=1)

    def forward(s, y, ex):
        return s.t.exp() * F.normalize(s.y(y), dim=1) @ ex.T


rows, ctrl = {}, []


def judge(name, l, lt, S):
    r = lt - torch.logsumexp(torch.cat([l, lt[:, None]], 1), 1)
    rows.setdefault(name, []).append(torch.stack([r / np.log(2), (torch.softmax(l, 1) * S).sum(1).double()]).cpu().numpy())


for k in range(int(a_), int(b_) + 1):
    torch.manual_seed(k)
    d = data(m, REC, f'_E{k}' if REC == 6 else f"_Z{k or ''}{SUF}", 300, .5, None, 'oofE' if REC == 6 else 'oofz')
    held = d['held']
    use = np.array(OLD)[kind]
    use[held] = 0
    use[np.load(T / f'bad{k}.npy')] = 0
    w = np.flatnonzero(use > 0)
    ww, tr = np.r_[w, held], np.setdiff1d(np.load(T / f"{'oofE' if REC == 6 else 'oofz'}_{m}.npz")['ids'], held)
    A = torch.linalg.cholesky(torch.linalg.inv(g(d['H'] @ d['H'].T + np.diag(d['noise']**2 / 5))))
    x, y, h = g(d['P'][w]) @ A, g(d['Y'][held]) @ A, g(d['P'][held]) @ A
    enc, enct = y @ x.T - .5 * (x**2).sum(1), (y * h).sum(1) - .5 * (h**2).sum(1)
    S = maps[torch.as_tensor(held, device=dev)] @ maps[torch.as_tensor(w, device=dev)].T
    lp = g(np.log(use[w]))
    # responses
    e = np.load(T / (f'e_{m}_6_E{k}.npz' if REC == 6 else f"e_{m}_7_Z{k or ''}{SUF}.npz"))
    z = g(tr_all @ e['W'])
    z_all = z
    if REC == 7:
        z = z[:, :int(arg.get('k7', 4))]                               # how many repeats it may learn from
    q = z[torch.as_tensor(tr, device=dev)]
    q = q - q.mean((0, 1))
    K = q.shape[1]
    C = (q.sum(1).T @ q.sum(1) - torch.einsum('nki,nkj->ij', q, q)) / (len(tr) * K * (K - 1))
    V = torch.linalg.eigh((C + C.T) / 2)[1].flip(1)[:, :400]
    z = z @ V
    c0 = z[torch.as_tensor(tr, device=dev)].mean((0, 1))
    sy = z.mean(1)[torch.as_tensor(tr, device=dev)].std(0).mean()
    Y = ((z - c0) / sy).float()
    Yh = ((z_all @ V - c0) / sy).float()[torch.as_tensor(held, device=dev)].mean(1)      # all repeats of the scored characters
    # images: contour components, scaled as in regev.py; the response model's prediction, honest for the training characters
    ti = torch.as_tensor(tr, device=dev)
    mu = f[ti].mean(0)
    ev, U = torch.linalg.eigh(torch.cov((f[torch.as_tensor(np.r_[tr, w[(w >= 2748) & (kind[w] <= 7)][::7]], device=dev)] - mu).T.double()))
    G = torch.cat([(f[i:i + 8192] - mu).double() @ U.flip(1)[:, :300] for i in range(0, len(f), 8192)])
    sx = G[ti].std(0).mean()
    G = (G / sx).float() * 2
    GM = torch.stack([((v - mu).double() @ U.flip(1)[:, :300] / sx).float() * 2 for v in moved])
    assert not (SHIFT and use_model)
    if use_model:
        P = g(d['P'])
        o = np.load(T / f'oofE_{m}.npz')
        P0 = P.clone()                                                 # training characters: the prediction of a model that never saw them, in the same coordinates
        P0[torch.as_tensor(o['ids'], device=dev)] = g(o['pred'].astype('f4') @ d['lin'] + d['off'])
        P0[torch.as_tensor(held, device=dev)] = P[torch.as_tensor(held, device=dev)]
        P0 = P0 @ A
        P0 = (P0 - P0[ti].mean(0)) / P0[ti].std(0).mean()
        G = torch.cat([G, P0.float()], 1)
    fold = np.random.default_rng(100 + k).permutation(len(tr)) % 5
    Q, FA, acc, Q16 = 0, 0, [], 0
    for j in range(5):
        a, b = ti[torch.as_tensor(fold != j, device=dev)], ti[torch.as_tensor(fold == j, device=dev)]
        net = Match(400, G.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        lab = torch.arange(len(a), device=dev)
        if SOFT:
            lab = (1 - SOFT) * torch.eye(len(a), device=dev) + SOFT * torch.softmax(BETA * mc[a] @ mc[a].T, 1)
        for step in range(steps):
            for u in opt.param_groups:
                u['lr'] = lr * min(1, (step + 1) / 50) * .5 * (1 + np.cos(np.pi * step / steps))
            r = torch.rand(len(a), K, device=dev)
            n = torch.randint(1, K + 1, (len(a), 1), device=dev)
            sel = (r.argsort(1).argsort(1) < n).float()
            yb = (Y[a] * sel[:, :, None]).sum(1) / n
            gx = GM[torch.randint(0, len(GM), (len(a),), device=dev), a] if SHIFT else G[a]
            if mix and step % 2:                                       # mixtures of two characters: response and image mixed alike
                pm, lam = torch.randperm(len(a), device=dev), torch.rand(len(a), 1, device=dev) * mix
                yb, gx = (1 - lam) * yb + lam * yb[pm], (1 - lam) * gx + lam * gx[pm]
            l = net(yb, net.emb(gx))
            loss = (F.cross_entropy(l, lab) + F.cross_entropy(l.T, lab)) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            ex = torch.cat([net.emb(G[torch.as_tensor(ww[i:i + 8192], device=dev)]) for i in range(0, len(ww), 8192)])
            q_, t_ = net(Y[torch.as_tensor(held, device=dev)].mean(1), ex).double(), net(Y[b].mean(1), ex).double()
            own = net(Y[b].mean(1), net.emb(G[b]))
            acc.append(float(-F.cross_entropy(own, torch.arange(len(b), device=dev)) + np.log(len(b))) / np.log(2))
            Q = Q + q_ / 5
            Q16 = Q16 + net(Yh, ex).double() / 5
            FA = FA + torch.stack([torch.logsumexp(v * t_, 0) - np.log(len(b)) for v in AS]) / 5
    n, i = len(held), torch.arange(len(held), device=dev)
    judge('response model alone', enc / t1 + lp, enct / t1, S)
    for t in (.75, .85):
        judge(f'response model alone, temperature x {t}', enc / t1 / t + lp, enct / t1 / t, S)
    wrong = torch.roll(Q, 1, 0)
    for v, fa in zip(AS, FA):
        l = v * Q - fa
        judge(f'+ {tag} x {v}', enc / t1 + lp + l[:, :len(w)], enct / t1 + l[i, len(w) + i], S)
        l = v * wrong - fa
        judge(f'  wrong response, {tag} x {v}', enc / t1 + lp + l[:, :len(w)], enct / t1 + l[i, len(w) + i], S)
    if REC == 7:
        np.savez(T / f'ev_{tag}s16_{m}_{k}{SUF}.npz', q=Q16.cpu().numpy().astype('f4'), fair=FA.cpu().numpy().astype('f4'), AS=np.array(AS), w=w, held=held)
    np.savez(T / f'ev_{tag}_{m}_{k}{SUF}.npz', q=Q.cpu().numpy().astype('f4'), fair=FA.cpu().numpy().astype('f4'), AS=np.array(AS), w=w, held=held)
    print(f'{m} part {k}: information about left-out training characters {np.mean(acc):.2f} bits of {np.log2((fold == 0).sum()):.1f} | {time.time() - t0:.0f}s', flush=True)
R = {k: np.concatenate(v, 1) for k, v in rows.items()}
b0 = R['response model alone']
for q, v in R.items():
    e = v - b0
    print(f'{m} {q:44s} rank {v[0].mean():.3f} ({e[0].mean():+.3f} +- {e[0].std() / len(e[0])**.5:.3f}) | sim {v[1].mean():.4f} ({e[1].mean():+.4f} +- {e[1].std() / len(e[1])**.5:.4f})')
print(f'{b0.shape[1]} characters {time.time() - t0:.0f}s')
