"""EXP256: neighbour score trained on real boundaries (pairs recovered by the solver), starting from the inside-trial networks of nce5.py.

Input is spikes only. Cross-fitted: model f never sees a pair that involves a character of fold f, and trial i of such a character is scored with model f,
so a link can never have been learned from itself (also not from another recording). Checked on pairs that are certain without this score (bcal.py).
usage: btrain.py mouse pairs_save out_tag folds(0,1,2,3) [steps lr net]      net: A = 0-50 ms, L = 50-100 ms"""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from nce import Rec, OUT, dev, z_
from nce5 import load5, fa, fb
from passchain import G

m, save, out = sys.argv[1:4]
folds = [int(f) for f in sys.argv[4].split(',')]
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 400
lr = float(sys.argv[6]) if len(sys.argv) > 6 else 3e-4
which = sys.argv[7] if len(sys.argv) > 7 else 'A'
fold = np.random.default_rng(11).permutation(G) % 4
Z = np.load(OUT / f'pairs_{save}.npz')
D = []
for j in range(1, 5):
    r = Rec(m, j)
    kind, lab = np.asarray(r.kind), np.asarray(r.label)
    i = np.where(kind == 0)[0]
    full = np.r_[i[np.argsort(lab[i], kind='stable')], np.where(kind == 2)[0]]
    net = load5(which, m, r.U)
    ii = torch.as_tensor(full, device=dev).split(2290)
    with torch.no_grad():
        xa = z_(torch.cat([fa(r, q, 250.) for q in ii])).half()
        xb = z_(torch.cat([fb(r, q, float(net.start), net.win) for q in ii])).half()
    tr, w, te = Z[f'{m}_{j}_train'], Z[f'{m}_{j}_w'], Z[f'{m}_{j}']
    te = te[:, (te < 4 * G).all(0)]
    D.append(dict(xa=xa, xb=xb, tr=tr, w=w, te=te))
    U = r.U
    del r


def nats(a, b, te, neg):
    """log-probability of the true partner among all others, both ways, after normalisation"""
    k = torch.arange(te.shape[1], device=dev)
    M = a[te[0]] @ torch.cat([b[te[1]], b[neg]]).T
    v = torch.zeros(M.shape[1], device=dev)
    for _ in range(6):
        u = -torch.logsumexp(M + v, 1)
        v = -torch.logsumexp(M + u[:, None], 0) + np.log(M.shape[0] / M.shape[1])
    return (M + u[:, None] + v)[k, k] + np.log(M.shape[1])


def check(net, f, scale=1.):
    net.eval()
    o = []
    with torch.no_grad():
        for d in D:
            te = d['te'][:, fold[d['te'][0] // 4] == f]
            a = torch.zeros(len(d['xa']), 0, device=dev)
            t0, t1 = torch.as_tensor(te[0], device=dev), torch.as_tensor(te[1], device=dev)
            neg = torch.as_tensor(np.random.default_rng(1).permutation(len(d['xa']))[:3000], device=dev)
            A = net.a(d['xa'][t0].float()) * scale
            B = net.b(torch.cat([d['xb'][t1], d['xb'][neg]]).float())
            n = len(t0)
            o.append(nats(A, B, torch.stack([torch.arange(n, device=dev)] * 2), torch.arange(n, len(B), device=dev)))
    net.train()
    return torch.cat(o)


for f in folds:
    torch.manual_seed(f)
    g = np.random.default_rng(f)
    t0 = time.time()
    net = load5(which, m, U)
    base = [round(float(check(net, f, s).mean()), 2) for s in (1., .7, .5, .35)]
    P_ = []
    for d in D:
        ok = (fold[d['tr'][0] // 4] != f) & (fold[d['tr'][1] // 4] != f)
        P_.append((d['tr'][:, ok], d['w'][ok] / d['w'][ok].sum()))
    net.train()
    with torch.no_grad():
        net.k -= .69 / 1
        if net.q:
            net.ku -= .69
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=.1)
    log = []
    for k in range(steps):
        d, (p, w) = D[k % 4], P_[k % 4]
        B = min(1500, p.shape[1])
        q = g.choice(p.shape[1], B, replace=False, p=w)
        i, j = torch.as_tensor(p[0, q], device=dev), torch.as_tensor(p[1, q], device=dev)
        neg = torch.as_tensor(g.integers(0, len(d['xa']), 1000), device=dev)
        A, C = net.a(d['xa'][torch.cat([i, neg])].float()), net.b(d['xb'][torch.cat([j, neg])].float())
        y = torch.arange(B, device=dev)
        loss = (F.cross_entropy(A[:B] @ C.T, y) + F.cross_entropy(C[:B] @ A.T, y)) / 2
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sched.step()
        if (k + 1) % (steps // 4) == 0:
            log.append(round(float(check(net, f).mean()), 2))
    q = check(net, f)
    print(f'{m} {which} fold {f}: training pairs {[p.shape[1] for p, _ in P_]}, certain unseen pairs {len(q)} | before, by weight 1/.7/.5/.35: {base} -> trained on boundaries {log} nats, deciles {np.round(np.percentile(q.cpu().numpy(), [5, 20, 50, 80, 95]), 1)} '
          f'| training loss gain {np.log(2500) - loss.item():.2f} | {time.time()-t0:.0f}s', flush=True)
    torch.save(dict(net=net.state_dict(), cfg=torch.load(OUT / f'nce5_{which}_{m}.pt', map_location='cpu', weights_only=False)['cfg']), OUT / f'nce5_{out}{which}{f}_{m}.pt')
