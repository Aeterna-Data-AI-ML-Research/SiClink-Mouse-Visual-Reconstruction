"""EXP256: recover the order inside each of the five passes (belief propagation).

Structure found in blocks.py / drift.py: training + Task 3 = five passes, every character once per pass; Task 1 separate, at one end.
Position = (character g, pass p), the same in all recordings. Each recording has four training trials of g for five passes; the empty one is Task 3.
Unknowns: next character in every pass [5, G, G], and the pass of every trial in every recording (prior from drift, passprior_*.npz).
Messages always leave out what the receiving link itself contributed.

usage: passchain.py vec_tag iterations recordings(all|mice1|mice2|a,b,..) save_name [key=value ...]
  pw   weight of the drift prior (1)      damp (.4)      ew  weight of the fast evidence (1)
  ctl=order   control: drift prior taken from a wrong character      ctl=flip:rec  time arrow of one recording reversed"""
import itertools
import sys
import time
import numpy as np
import torch
from nce import OUT, dev

G, P = 2748, 5
PM = torch.as_tensor(list(itertools.permutations(range(P), 4)), device=dev)  # trial k -> pass
W4 = [[torch.where(PM[:, k] == p)[0] for p in range(P)] for k in range(4)]
EMPTY = [torch.where((PM != p).all(1))[0] for p in range(P)]


def load(tag, n, pw=1., ctl='', prior='', ew=1.):
    z = np.load(OUT / f'tw{tag}_{n}.npz')
    q = np.load(OUT / f'passprior{prior}_{n}.npz')
    kind, lab = z['kind'], z['label']
    i = np.where(kind == 0)[0]
    tr = i[np.argsort(lab[i], kind='stable')]
    t3 = np.where(kind == 2)[0]
    T = lambda k: torch.as_tensor(np.concatenate([z[k][tr], z[k][t3]])).to(dev)
    x = dict(name=n, a=T('a') * ew, b=T('b'), ll=torch.as_tensor(q['ll']).to(dev) * pw, ll3=torch.as_tensor(q['ll3']).to(dev) * pw)
    if ctl == 'order':
        x['ll'] = x['ll'][torch.randperm(G, device=dev)]
    if ctl == f'flip:{n}':
        x['ll'], x['ll3'] = x['ll'].flip(-1), x['ll3'].flip(-1)
    N = len(x['a'])
    v = torch.zeros(N, device=dev)  # every trial has one successor and one predecessor among training + Task 3
    for _ in range(8):
        u, acc = [], torch.full((N,), -torch.inf, device=dev)
        for i in torch.arange(N, device=dev).split(2290):
            M = x['a'][i] @ x['b'].T
            M[torch.arange(len(i), device=dev), i] = -1e4
            w = -torch.logsumexp(M + v, 1)
            u.append(w)
            acc = torch.logaddexp(acc, torch.logsumexp(M + w[:, None], 0))
        v = -acc
    x['u'], x['v'] = torch.cat(u) + np.log(N), v
    return x


class Chain:
    def __init__(s, recs, ew=1., C=458, slack=2e-3):
        s.R, s.ew, s.slack = recs, ew, slack
        s.ch = [slice(k, min(k + C, G)) for k in range(0, G, C)]
        z = torch.zeros(G, 4, P, device=dev)
        for x in recs:
            x['I'], x['O'] = z.clone(), z.clone()
            s.marg(x)
        s.lam = None

    def marg(s, x):
        """probabilities of trial k at pass p, leaving out the outgoing (F) or incoming (B) message of that very position; post = all evidence"""
        W = sum((x['ll'] + x['I'] + x['O'])[:, k][:, PM[:, k]] for k in range(4))
        for name, own in (('F', 'O'), ('B', 'I'), ('post', None)):
            out = torch.zeros(G, 4, P, device=dev)
            for p in range(P):
                t = torch.stack([torch.logsumexp(W[:, W4[k][p]], 1) - (x[own][:, k, p] if own else 0) for k in range(4)] + [torch.logsumexp(W[:, EMPTY[p]], 1)], 1)
                out[:, :, p] = torch.softmax(t, 1)[:, :4]
            x[name] = out

    def like(s, x, c):
        i = slice(4 * c.start, 4 * c.stop)
        M = (x['a'][i] @ x['b'][:4 * G].T + x['u'][i][:, None] + x['v'][:4 * G]) * s.ew
        return M.clamp(-20, 14).exp().reshape(c.stop - c.start, 4, -1)  # [character, trial, next trial]

    def evidence(s, x, c, E):
        """log-likelihood ratio of every link of the rows c in every pass: [pass, row, G]"""
        n = c.stop - c.start
        L = torch.bmm(E.transpose(1, 2), x['F'][c]).reshape(n, G, 4, P)
        q = (L * x['B']).sum(2)
        return torch.log(q + 1 - x['F'][c].sum(1)[:, None] * x['B'].sum(1) + 1e-6).permute(2, 0, 1), L

    def balance(s, lam, it=10):
        d = torch.arange(G, device=dev)
        lam[:, d, d] = -40
        bg = float(np.log(s.slack))
        v = getattr(s, 'lv', torch.zeros(P, G, device=dev))
        for _ in range(it):
            u = -torch.logaddexp(torch.logsumexp(lam + v[:, None], 2) - np.log(G), torch.tensor(bg, device=dev))
            v = -torch.logaddexp(torch.logsumexp(lam + u[:, :, None], 1) - np.log(G), torch.tensor(bg, device=dev))
        s.lu, s.lv = u, v
        return lam

    def step(s, damp=.4):
        lam = torch.zeros(P, G, G, device=dev)
        for x in s.R:
            for c in s.ch:
                lam[:, c] += s.evidence(x, c, s.like(x, c))[0]
        s.lam = s.balance(lam)
        for x in s.R:
            O, I = torch.zeros(G, 4, P, device=dev), torch.zeros(G, 4, P, device=dev)
            mb, mf = 1 - x['B'].sum(1), 1 - x['F'].sum(1)  # empty positions [G, pass]
            wt = torch.zeros(G, P, device=dev)
            for c in s.ch:
                n = c.stop - c.start
                E = s.like(x, c)
                own, L = s.evidence(x, c, E)
                Q = (s.lam[:, c] - own + s.lu[:, c][:, :, None] + s.lv[:, None] - np.log(G)).exp()
                Q = Q / (Q.sum(2, keepdim=True) + s.slack)  # [pass, row, G]
                t = Q.permute(1, 2, 0)  # [row, G, pass]
                O[c] = torch.bmm(E, (t[:, :, None] * x['B']).reshape(n, 4 * G, P)) + (t * mb).sum(1)[:, None] + s.slack
                I += (L * t[:, :, None]).sum(0) + (t * mf[c][:, None]).sum(0)[:, None]
                wt += t.sum(0)
            I = (I + s.slack) / (wt[:, None] + s.slack)
            x['O'] = damp * x['O'] + (1 - damp) * torch.log(O)
            x['I'] = damp * x['I'] + (1 - damp) * torch.log(I)
            s.marg(x)

    def links(s):
        return (s.lam + s.lu[:, :, None] + s.lv[:, None] - np.log(G)).exp()

    def report(s, it, t0):
        Q = s.links()
        p, j = Q.max(2)
        r = torch.arange(G, device=dev)
        loops = sum(int(((j[q][j[q]] == r) & (p[q] > .5)).sum()) for q in range(P))
        cert = [float(x['post'].amax(2).mean()) for x in s.R]
        print(f'it {it:2d} {time.time()-t0:4.0f}s links p>.5 {int((p > .5).sum())} p>.9 {int((p > .9).sum())} p>.99 {int((p > .99).sum())} of {P * G} | by pass (p>.9) {[int((q > .9).sum()) for q in p]} | '
              f'expected right {float(p.sum()):.0f} | loops {loops} | pass certainty by recording {np.round(cert, 2)}', flush=True)
        return p, j


if __name__ == '__main__':
    tag, iters, which, save = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    opt = dict(a.split('=') for a in sys.argv[5:])
    allr = [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5)]
    names = allr if which == 'all' else [n for n in allr if n.startswith(which)] if ',' not in which and '_' not in which else which.split(',')
    t0 = time.time()
    torch.manual_seed(0)
    S = Chain([load(tag, n, float(opt.get('pw', 1)), opt.get('ctl', '')) for n in names], float(opt.get('ew', 1)))
    for it in range(1, iters + 1):
        S.step(float(opt.get('damp', .4)))
        if it in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40) or it == iters:
            p, j = S.report(it, t0)
            np.savez(OUT / f'chain_{save}.npz', p=p.cpu().numpy(), j=j.cpu().numpy(), names=names, post=np.stack([x['post'].cpu().numpy() for x in S.R]))
