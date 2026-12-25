"""EXP259: which trial of a character sits at which of its places, for every recording, with the repaired sequence (t1repair.py). Forward and backward beliefs, one trial per place and one place per trial.
Check without any truth: the forward belief (everything before a place) and the backward belief (everything after it) are independent; how often do they point at the same trial? Chance: 5%.
writes t1place2_{mouse}_{session}.npz: seq, cut, place and probability p of every trial, trial = its row in ev_*.npz        usage: t1trial.py [seq=t1seq2] [it=5]"""
import sys
import time
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment as lsa
from t1chain import balance, REC, T, D
torch.set_num_threads(5)
opt = dict(q.split('=') for q in sys.argv[1:])
E = D + 'exp259_overnight/'
z = np.load(E + f"{opt.get('seq', 't1seq2')}.npz")
seq, cut = z['seq'].astype(int), z['cut'].astype(bool)
n = len(seq)
s = torch.as_tensor(seq)
I = s[:, None] * 20 + torch.arange(20)
B, own = [], []
for m, j in REC:
    name = lsa(-np.log(np.load(E + f't1place_{m}_{j}.npz')['Q'] + 1e-9))[1]
    o = (np.argsort(name)[:, None] * 20 + np.arange(20)).ravel()
    S = torch.from_numpy(np.load(T + f'S_{m}_{j}.npy')[o][:, o].astype('f4'))
    S.fill_diagonal_(-30.)
    u, v = balance(S)
    S += u[:, None]
    S += v
    B.append(S.clamp_(-9, 9)[I[:-1, :, None], I[1:, None]].exp())
    own.append(o)
B = torch.stack(B, 1)                                             # [n - 1, 8, 20, 20]
places = [torch.as_tensor(np.flatnonzero(seq == c)) for c in range(340)]
loc = torch.ones(n, 8, 20)
for it in range(int(opt.get('it', 1))):
    f, b = torch.ones(n, 8, 20), torch.ones(n, 8, 20)
    for k in range(1, n):
        if not cut[k]:
            x = f[k - 1] * loc[k - 1]
            x = .97 * x / x.sum(1, keepdim=True) + .03 / 20
            y = torch.bmm(x[:, None], B[k - 1])[:, 0]
            f[k] = y / y.mean(1, keepdim=True)
    for k in range(n - 2, -1, -1):
        if not cut[k + 1]:
            x = b[k + 1] * loc[k + 1]
            x = .97 * x / x.sum(1, keepdim=True) + .03 / 20
            y = torch.bmm(B[k], x[:, :, None])[:, :, 0]
            b[k] = y / y.mean(1, keepdim=True)
    if it == 0:
        same = (f.argmax(2) == b.argmax(2)).float()
        inner = torch.as_tensor(~cut) & torch.as_tensor(np.r_[~cut[1:], False])
        print('forward and backward beliefs name the same trial, by recording', same[inner].mean(0).numpy().round(3).tolist(), '(chance 0.05)', flush=True)
    M = torch.log(f + .02) + torch.log(b + .02)
    post = torch.zeros(n, 8, 20)
    for c, q in enumerate(places):
        W = M[q].permute(1, 0, 2)                                     # [8, places, 20]
        if len(q) < 20:                                               # missing places take the rest
            W = torch.cat([W, torch.full((8, 20 - len(q), 20), 0.)], 1)
        u, v = torch.zeros(8, W.shape[1], 1), torch.zeros(8, 1, 20)
        for _ in range(30):
            v = -torch.logsumexp(W + u, 1, keepdim=True)
            u = -torch.logsumexp(W + v, 2, keepdim=True)
        post[q] = (W + u + v).exp()[:, :len(q)].permute(1, 0, 2)
        loc[q] = (v - v.amax(2, keepdim=True)).exp().permute(1, 0, 2).expand(-1, -1, -1).reshape(1, 8, 20).expand(len(q), 8, 20)
    top = post.amax(2)
    print(f'round {it}: certainty by recording {top.mean(0).numpy().round(3).tolist()}, places settled above .8: {(top > .8).float().mean(0).numpy().round(3).tolist()}', flush=True)
for r, (m, j) in enumerate(REC):
    place, p = np.full(6800, -1), np.zeros(6800, 'f4')
    k = post[:, r].argmax(1).numpy()
    t = own[r][seq * 20 + k]                                          # trial in the order of the Task 1 groups
    w = top[:, r].numpy()
    o = np.argsort(w)
    place[t[o]], p[t[o]] = np.arange(n)[o], w[o]
    char = np.empty(6800, int)
    char[own[r]] = np.arange(6800) // 20
    np.savez(E + f't1place2_{m}_{j}.npz', char=char, seq=seq, cut=cut, place=place, p=p, trial=np.load(T + f'trial_{m}_{j}.npy'))
    print(m, j, f'trials with a settled place (> .8): {int((p > .8).sum())}', flush=True)
