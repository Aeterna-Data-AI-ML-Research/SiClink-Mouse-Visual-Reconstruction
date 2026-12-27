"""EXP263: Task 3, mouse 2, third readout test on the dumps of cloud/job95.sh: recalibration in the SIGNAL space.
The first test (dumpfit.py) corrected the noise in the directions where the rests are largest. Here: the K directions in which the network's predictions differ most BETWEEN the listed places.
In that space, from the true places of three recordings: slope of the measured on the predicted value per direction (how much of a predicted difference is real) and the full K x K covariance of what is left.
  lda      Gaussian evidence with those slopes and that covariance, weight fitted
  +ll      a * ll + b * lda                         (ll = the network's own score in 5 ms bins)
  diag     as lda, covariance without its off-diagonal part (control: is it the slopes or the shared noise?)
Fitted on three recordings, judged on the fourth. Both networks: evidence of both, one weight each kind.          usage: dumpfit3.py dir tag[,tag2]"""
import sys
import math
import numpy as np
import torch
from pathlib import Path
D, tags, m, G = Path(sys.argv[1]), sys.argv[2].split(','), 'mice2', 2748
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
torch.set_num_threads(4)
REC = []
for j in range(1, 5):
    r = {}
    for t in tags:
        z = np.load(D / f'dump_{t}_{m}_{j}.npz')
        true = torch.as_tensor((z['gap'] % G) == z['hid'][:, None])
        ok = true.any(1)
        lam = torch.as_tensor(z['lam'].astype('f4')).flatten(2)[ok].to(dev)
        N = torch.as_tensor(z['N'].astype('f4')).flatten(1)[ok].to(dev)
        r[t] = dict(lam=2 * (lam + .375).sqrt(), x=2 * (N + .375).sqrt(), ll=torch.as_tensor(z['ll'].astype('f4'))[ok].to(dev))      # square roots: noise about 1 everywhere
        r['true'] = true[ok].to(dev)
    REC.append(r)


def judge(s, true):
    lp = torch.logsumexp(s.masked_fill(~true, -1e9), 1) - torch.logsumexp(s, 1)
    return float(true[torch.arange(len(s)), s.argmax(1)].float().mean()), float(lp.detach().mean()) / math.log(2), lp


def weigh(cols, trues, steps=250):
    """weights of the evidences: cols [recording][kind] -> positive weights"""
    a = torch.full((len(cols[0]),), -1., device=dev, requires_grad=True)
    opt = torch.optim.Adam([a], lr=.05)
    for _ in range(steps):
        loss = -sum(judge(sum(w * c for w, c in zip(a.exp(), cs)), t)[2].sum() for cs, t in zip(cols, trues)) / sum(len(t) for t in trues)
        opt.zero_grad(); loss.backward(); opt.step()
    return a.detach().exp()


def lda(t, h, K, full=True):
    """evidence of every recording with slopes and covariance from the recordings other than h"""
    tr = [REC[i] for i in range(4) if i != h]
    S = sum(torch.einsum('npf,npg->fg', q, q) for q in ((r[t]['lam'] - r[t]['lam'].mean(1, keepdim=True)) for r in tr))
    U = torch.linalg.eigh(S)[1].flip(1)[:, :K]
    X = torch.cat([r[t]['x'] @ U for r in tr])
    L = torch.cat([(r[t]['lam'] @ U)[torch.arange(len(r['true'])), r['true'].float().argmax(1)] for r in tr])
    mx, ml = X.mean(0), L.mean(0)
    sl = ((X - mx) * (L - ml)).sum(0) / ((L - ml)**2).sum(0)
    e = (X - mx) - sl * (L - ml)
    C = e.T @ e / len(e)
    if not full:
        C = torch.diag(torch.diagonal(C))
    A = torch.linalg.inv(C + 1e-3 * torch.eye(K, device=dev))
    out = []
    for r in REC:
        d = (r[t]['x'] @ U - mx)[:, None] - sl * (r[t]['lam'] @ U - ml)
        out.append(-.5 * ((d @ A) * d).sum(2))
    return out, sl, torch.diagonal(C)


res = {}
def add(name, ev):
    """ev: h -> [recording][kind]"""
    for h in range(4):
        E = ev(h)
        o = [i for i in range(4) if i != h]
        w = weigh([E[i] for i in o], [REC[i]['true'] for i in o])
        res.setdefault(name, []).append(judge(sum(a * c for a, c in zip(w, E[h])), REC[h]['true'])[:2] + tuple(float(q) for q in w))


for t in tags:
    add(f'{t} ll', lambda h: [[r[t]['ll']] for r in REC])
    for K in (10, 20, 40, 80):
        cache = {h: lda(t, h, K) for h in range(4)}
        if K in (20, 80):
            print(f'{t}, {K} directions: slopes ' + ' '.join(f'{float(q):.2f}' for q in cache[0][1][:20]) + ' | noise ' + ' '.join(f'{float(q):.1f}' for q in cache[0][2][:12]), flush=True)
        add(f'{t} lda{K}', lambda h: [[a] for a in cache[h][0]])
        add(f'{t} ll+lda{K}', lambda h: [[r[t]['ll'], a] for r, a in zip(REC, cache[h][0])])
        if K in (20, 40):
            cd = {h: lda(t, h, K, False)[0] for h in range(4)}
            add(f'{t} ll+diag{K}', lambda h: [[r[t]['ll'], a] for r, a in zip(REC, cd[h])])
if len(tags) > 1:
    add('all ll', lambda h: [[r[t]['ll'] for t in tags] for r in REC])
    for K in (20, 40, 80):
        cache = {(t, h): lda(t, h, K)[0] for t in tags for h in range(4)}
        add(f'all ll + lda{K}', lambda h: [[r[t]['ll'] for t in tags] + [cache[t, h][i] for t in tags] for i, r in enumerate(REC)])
for k, v in res.items():
    v = np.array(v)
    print(f'   {k:18s} named right {v[:, 0].mean():.4f} ({" ".join(f"{x:.3f}" for x in v[:, 0])})   bits {v[:, 1].mean():+.3f} ({" ".join(f"{x:+.2f}" for x in v[:, 1])})   weights ' + ' '.join(f'{x:.2f}' for x in v[:, 2:].mean(0)), flush=True)
