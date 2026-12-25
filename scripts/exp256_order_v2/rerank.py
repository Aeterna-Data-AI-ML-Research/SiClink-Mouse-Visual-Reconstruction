"""EXP258: can the evidence for a gap be combined better than with five fixed weights? Conditional logit over the 160 likeliest gaps of a trial, with weights that may depend
on whether the neighbours of the gap are known. Fitted on three recordings, judged on the fourth. Nothing in it says which characters were hidden.
usage: rerank.py mouse gaps chain decode [argap tag,...]"""
import sys
import numpy as np
import torch
from nce import OUT
from passchain import G, P

m, gaps, chain, name = sys.argv[1:5]
tags = sys.argv[5].split(',') if len(sys.argv) > 5 else []
torch.set_num_threads(4)
J = np.load(OUT / f'joint_{chain}.npz')
nx = np.where(J['p'] > .5, J['j'], -1)
pv = np.full_like(nx, -1)
for p in range(P):
    g = np.where(nx[p] >= 0)[0]
    pv[p, nx[p, g]] = g
ps = np.load(OUT / f'passes_{name}_{m}.npz')
D = []
for j in range(1, 5):
    z = np.load(OUT / f'gaps_{gaps}_{m}_{j}.npz')
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
    gap, pr, parts = z['gap'][G:].astype(int), z['p'][G:].astype('f8'), z['parts'][G:].astype('f8')
    post = ps[f'post{j}'].copy()
    post[h, 3] = 0
    kn = post.max(1)                                              # [character, pass]: how surely a known trial sits there
    near = lambda st: np.where(st[gap // G, gap % G] >= 0, kn[st[gap // G, gap % G].clip(0), gap // G], 0)
    L, R = near(pv), near(nx)
    lp = np.log(pr / pr.sum(1, keepdims=True) + 1e-9)
    parts = parts - parts.max(1, keepdims=True)
    F = dict(lp=lp, **{f'part{k}': parts[:, :, k] for k in range(parts.shape[2])})
    base = list(F)
    for k in range(parts.shape[2]):
        F |= {f'p{k}L': parts[:, :, k] * (L - .7), f'p{k}R': parts[:, :, k] * (R - .7), f'p{k}sq': -np.sqrt(-parts[:, :, k] + 1e-6)}
    for t in tags:
        q = np.load(OUT / f'argap_{t}_{m}.npz')[f'll{j}'].astype('f8')
        F |= {f'{t}_{k}': (q[:, :, k] - q[:, :, k].mean(1, keepdims=True)) / 10 for k in range(q.shape[2])}
    D.append(dict(F=F, hit=torch.as_tensor(gap % G == h[:, None]), ch=gap % G))
allk = list(D[0]['F'])
sets = {'old decoder, own temperature': ['lp'], 'free weights': base, '+ known neighbours': [k for k in allk if not k.endswith('sq') and not k[0] == 't'], '+ curved': [k for k in allk if not any(k.startswith(t + '_') for t in tags)]}
if tags:
    sets |= {'old + network': ['lp'] + [k for k in allk if any(k.startswith(t + '_') for t in tags)], 'everything': allk}


def right(q, d):
    n = np.arange(len(q))[:, None] * G + d['ch']
    c = np.bincount(n.reshape(-1), q.reshape(-1), minlength=len(q) * G).reshape(len(q), G)
    return d['hit'].numpy()[np.arange(len(q)), (d['ch'] == c.argmax(1)[:, None]).argmax(1)]


ref = None
for s, ks in sets.items():
    X = [torch.tensor(np.stack([d['F'][k] for k in ks], 2)) for d in D]
    hit, bits = [], []
    for j in range(4):
        tr = [i for i in range(4) if i != j]
        sd = torch.cat([X[i].reshape(-1, len(ks)) for i in tr]).std(0).clamp_min(1e-6)
        w0 = torch.zeros(len(ks), dtype=torch.double)
        w0[0] = float(sd[0])
        w = w0.clone().requires_grad_(True)
        o = torch.optim.LBFGS([w], max_iter=200, line_search_fn='strong_wolfe')

        def closure():
            o.zero_grad()
            l = 0
            for i in tr:
                q = torch.log_softmax(X[i] / sd @ w, 1)
                on = D[i]['hit'].any(1)
                l = l - torch.logsumexp(q[on].masked_fill(~D[i]['hit'][on], -1e9), 1).sum()
            l = l / 1647 + .003 * ((w - w0)**2).sum()
            l.backward()
            return l
        o.step(closure)
        q = torch.softmax(X[j] / sd @ w.detach(), 1)
        hit.append(right(q.numpy(), D[j]))
        bits.append(float(torch.log2((q * D[j]['hit']).sum(1) + 1e-5).mean()) + np.log2(G))
    a = np.concatenate(hit).astype(float)
    ref = a if ref is None else ref
    d = a - ref
    print(f'{s:32s} right {a.mean():.4f} {np.round([h.mean() for h in hit], 3)} | bits {np.mean(bits):.3f} | against the first line {d.mean():+.4f} +- {d.std() / len(d)**.5:.4f}')
