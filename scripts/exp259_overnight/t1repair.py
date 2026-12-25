"""EXP259: repairs the Task 1 sequence. Places that were skipped by the beam search are put back between the two places they fit.

Every round: forward and backward beliefs along the current pieces of the sequence for all eight recordings; weak links cut it into pieces; characters that are left over (each has 20 shows) are tried in every cut,
judged by both neighbours in all recordings; the best one-to-one choice is inserted.
usage: t1repair.py [seq=t1seq] [out=t1seq2] [rounds=12] [thr=4] [drop=r,r2: recordings that take no part]"""
import sys
import time
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment as lsa
from t1chain import balance, REC, T, D
torch.set_num_threads(5)
opt = dict(q.split('=') for q in sys.argv[1:])
thr = float(opt.get('thr', 4))
t0 = time.time()
E = D + 'exp259_overnight/'
L = []
for m, j in REC:
    Q = np.load(E + f't1place_{m}_{j}.npz')['Q']
    name = lsa(-np.log(Q + 1e-9))[1]
    o = (np.argsort(name)[:, None] * 20 + np.arange(20)).ravel()
    S = torch.from_numpy(np.load(T + f'S_{m}_{j}.npy')[o][:, o].astype('f4'))
    S.fill_diagonal_(-30.)
    u, v = balance(S)
    S += u[:, None]
    S += v
    S.clamp_(-9, 9)
    if str(len(L)) in opt.get('drop', '').split(','):
        S.zero_()                                                  # takes no part
    L.append(S.half())
print(f'loaded {time.time()-t0:.0f}s', flush=True)
one = torch.ones(8, 20) / 20


def beliefs(seq, cut):
    """cut[n]: no link between n-1 and n. -> forward f, backward b [n, 8, 20], evidence of every link [n]"""
    n = len(seq)
    s = torch.as_tensor(seq)
    I = s[:, None] * 20 + torch.arange(20)
    B = torch.stack([x[I[:-1, :, None], I[1:, None]].float().exp() for x in L], 1)          # [n-1, 8, 20, 20]
    f, b = one.expand(n, 8, 20).clone(), one.expand(n, 8, 20).clone()
    for k in range(1, n):
        if not cut[k]:
            y = torch.bmm(f[k - 1][:, None], B[k - 1])[:, 0]
            f[k] = .97 * y / y.sum(1, keepdim=True) + .03 / 20
    for k in range(n - 2, -1, -1):
        if not cut[k + 1]:
            y = torch.bmm(B[k], b[k + 1][:, :, None])[:, :, 0]
            b[k] = .97 * y / y.sum(1, keepdim=True) + .03 / 20
    ev = torch.zeros(n, 8)
    ev[1:] = torch.log(torch.einsum('nra,nrab,nrb->nr', f[:-1], B, b[1:]) + 1e-3)
    return f, b, ev


def occupancy(seq, f, b, good):
    """[8, 340 * 20] how surely each trial is taken by a good place"""
    g = f * b
    g = g / g.sum(2, keepdim=True)
    o = torch.zeros(8, 6800)
    I = torch.as_tensor(seq)[:, None] * 20 + torch.arange(20)
    for r in range(8):
        o[r].index_add_(0, I[good].reshape(-1), g[good, r].reshape(-1))
    return o.clamp(max=1.), g


z = np.load(E + f"{opt.get('seq', 't1seq')}.npz")
seq = z['seq'].astype(int)
cut = np.zeros(len(seq), bool)
cut[0] = True
for rd in range(int(opt.get('rounds', 12))):
    f, b, ev = beliefs(seq, cut)
    s = ev.sum(1).numpy()
    s[cut] = -9
    link = np.r_[s[1:], -9]
    bad = np.maximum(s, 0) + np.maximum(link, 0) < (thr if rd else 2 * thr)      # judged by both neighbours together: a quiet trial has two weak links
    good = ~bad
    cnt = np.bincount(seq[good], minlength=340)
    for c in np.flatnonzero(cnt > 20):                             # too many shows: the weakest place goes
        k = np.flatnonzero((seq == c) & good)
        k = k[np.argsort((np.maximum(s, 0) + np.maximum(link, 0))[k])][:cnt[c] - 20]
        good[k] = False
    # drop bad places, links across them are cut
    idx = np.flatnonzero(good)
    ncut = np.array([True] + [s[k] < (0 if rd else thr) or k - 1 != q for q, k in zip(idx[:-1], idx[1:])])
    left = 20 - np.bincount(seq[idx], minlength=340)
    print(f'round {rd}: places {len(seq)}, in good pieces {len(idx)}, pieces {int(ncut.sum())}, shows left over {int(left.sum())}; evidence per good link {s[idx][~ncut].mean():.2f} | {time.time()-t0:.0f}s', flush=True)
    seq, cut, f, b = seq[idx], ncut, f[idx], b[idx]
    if left.sum() == 0 and ncut.sum() < 3 or rd == int(opt.get('rounds', 12)) - 1:
        break
    f, b, ev = beliefs(seq, cut)
    occ, g = occupancy(seq, f, b, np.ones(len(seq), bool))
    free = (1 - occ).clamp_min(.01)
    items = np.repeat(np.arange(340), left)
    if not len(items):
        items = np.zeros(0, int)
    # cuts: between the end of one piece and the start of the next one (also before the first and after the last)
    J = np.flatnonzero(np.r_[cut, True])
    A = [k - 1 if k > 0 else -1 for k in J]
    Bn = [k if k < len(seq) else -1 for k in J]
    # joining two pieces directly, any order: evidence end -> start
    G1, G2 = torch.zeros(len(J), 340), torch.zeros(len(J), 340)
    both = torch.zeros(len(J), 340)
    direct = torch.zeros(len(J))
    for r in range(8):
        fr = free[r]
        nf = fr.view(340, 20).sum(1).clamp_min(1)
        for a in range(0, len(J), 100):
            k = np.arange(a, min(a + 100, len(J)))
            ea = torch.as_tensor([A[q] for q in k])
            eb = torch.as_tensor([Bn[q] for q in k])
            sa, sb = torch.as_tensor(seq)[ea.clamp_min(0)], torch.as_tensor(seq)[eb.clamp_min(0)]
            ra = L[r][(sa[:, None] * 20 + torch.arange(20)).reshape(-1)].float().exp().view(len(k), 20, 6800)
            x = torch.bmm(f[ea.clamp_min(0), r][:, None], ra)[:, 0]
            x[ea < 0] = 1.
            cb = L[r][:, (sb[:, None] * 20 + torch.arange(20)).reshape(-1)].float().exp().view(6800, len(k), 20)
            y = torch.einsum('tkb,kb->kt', cb, b[eb.clamp_min(0), r])
            y[eb < 0] = 1.
            sm = lambda q: torch.log((q * fr).view(len(k), 340, 20).sum(2) / nf + 1e-3)
            both[k] += sm(x * y)
            G1[k] += sm(x)
            G2[k] += sm(y)
            ii = (sb[:, None] * 20 + torch.arange(20))
            dd = torch.log((x.gather(1, ii) * b[eb.clamp_min(0), r]).sum(1) + 1e-3)
            dd[(ea < 0) | (eb < 0)] = -1.
            direct[k] += dd
    if not len(items):
        break
    gain = torch.maximum(both, torch.maximum(G1, G2) - 2.)
    W = gain[:, items].numpy()
    a, c = lsa(-np.maximum(W, 0))
    low = thr + max(0, 3 - rd)                                   # the clearest ones first
    ins = {int(J[k]): (int(items[q]), float(both[k, items[q]]), float(G1[k, items[q]]), float(G2[k, items[q]])) for k, q in zip(a, c) if W[k, q] > low}
    print(f'   cuts {len(J)}, inserted {len(ins)}, average gain {np.mean([W[k, q] for k, q in zip(a, c) if W[k, q] > low]) if ins else 0:.1f}', flush=True)
    if not ins:
        break
    ns, nc = [], []
    for k in range(len(seq) + 1):
        if k in ins:
            ns.append(ins[k][0])
            nc.append(k == 0)
            if k < len(seq):
                ns.append(seq[k])
                nc.append(False)
        elif k < len(seq):
            ns.append(seq[k])
            nc.append(bool(cut[k]))
    seq, cut = np.array(ns), np.array(nc)
f, b, ev = beliefs(seq, cut)
g = f * b
g = g / g.sum(2, keepdim=True)
print(f'final: {len(seq)} places in {int(cut.sum())} pieces, characters with 20 shows {int((np.bincount(seq, minlength=340) == 20).sum())}; belief in one trial by recording {g.amax(2).mean(0).numpy().round(3).tolist()} | {time.time()-t0:.0f}s')
np.savez(E + f"{opt.get('out', 't1seq2')}.npz", seq=seq, cut=cut, ev=ev.numpy(), belief=g.numpy().astype('f4'))
