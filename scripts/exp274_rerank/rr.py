"""EXP274 (Dec 30): does a small learned re-ranking step add to the linear combination of Task 3 clues? Idea seen in the public repository phytocare/SiCink (reference/scope14_*.py, a listwise correction over a shortlist);
this is our own test on our own saved rehearsal numbers, no code taken. Hidden rehearsal trials only, 160 listed places per trial, without the one-to-one matching (same yardstick as fitq.py).
For each recording j: linear weights from the other three (assign6.fit), a small network trained on those three (one of them in turn held back to choose the number of epochs and the strength), judged on j.
usage: rr.py mouse SPEC [hidden=32] [seeds=3] [feat=all|lin]      SPEC as in fitq.py, e.g. 8c:0,1,2+8d:1,2+8h:1,2+F:1+G:1,2      light: CPU, 3 threads, under 1 GB"""
import sys
import time
import numpy as np
import torch
from scipy.special import logsumexp
sys.path.insert(0, '../exp256_order_v2')
m, sp = sys.argv[1], sys.argv[2]
arg = dict(hidden='32', seeds='3', feat='all'); arg.update(a.split('=', 1) for a in sys.argv[3:])
TAGS = dict(mice2='cf0P,crfP,cf2P,crf2P,gf0,grf,k8f,k9f', mice1='cf0P,crfP,c0P,cr0P,k8f,k9f')[m]
sys.argv = ['assign6.py', m, TAGS, 'reh=p2', 'free=t2', 'cut=hmm']
import assign6 as A
from nce import OUT
from passchain import G
torch.set_num_threads(3); t0 = time.time(); torch.set_grad_enabled(True)                                # the decode modules switch gradients off
D = A.load('p2', TAGS.split(','), 't2'); X0 = [d['X'] for d in D]


def col(tag, j, n):
    c = np.load(OUT / f'clue{tag}_p2_t2_{m}_{j}.npy').astype('f8'); return c if len(c) == n else np.concatenate([np.zeros((n - len(c),) + c.shape[1:]), c])


for i, d in enumerate(D):
    C = [X0[i]]
    for q in [q for q in sp.split('+') if q]: t, k = q.split(':'); c = col(t, i + 1, len(X0[i]))[:, :, [int(a) for a in k.split(',')]]; C.append(c - c.mean(1, keepdims=True))
    d['X'] = np.concatenate(C, 2)


def rows(d, w):
    """features [n, 160, F], linear log belief [n, 160], position of the truth (-1: not in the list)"""
    x = d['X'][G:].copy(); x[:, :, 0] = d['logp'][G:]; cl = np.broadcast_to(d['clue'], (len(d['X']), 160))[G:]; s = x @ w + cl; lp = s - logsumexp(s, 1, keepdims=True)
    h = d['gap'][G:] % G == d['hid'][:, None]; y = np.where(h.any(1), h.argmax(1), -1)
    z = x * w                                                        # each clue on the scale of its weight
    f = [lp[:, :, None], (lp - lp.max(1, keepdims=True))[:, :, None], np.exp(lp)[:, :, None], cl[:, :, None] - cl.mean(1, keepdims=True)[:, :, None]]
    if arg['feat'] == 'all':
        f += [z - z.mean(1, keepdims=True), z - z.max(1, keepdims=True)]
        rk = lp.argsort(1)[:, ::-1].argsort(1); f.append(np.log1p(rk)[:, :, None])
        srt = np.sort(lp, 1)[:, ::-1]; g = np.stack([srt[:, 0], srt[:, 0] - srt[:, 1], srt[:, 0] - srt[:, 4], -(np.exp(lp) * lp).sum(1), z.std(1).mean(1)], 1)   # summary of the list, the same for all its places
        f.append(np.broadcast_to(g[:, None], (len(g), 160, g.shape[1])))
    return np.concatenate(f, 2).astype('f4'), lp.astype('f4'), y


class Net(torch.nn.Module):
    def __init__(s, nf, nh):
        super().__init__(); s.a = torch.nn.Sequential(torch.nn.Linear(nf, nh), torch.nn.GELU(), torch.nn.Linear(nh, nh), torch.nn.GELU()); s.b = torch.nn.Sequential(torch.nn.Linear(2 * nh, nh), torch.nn.GELU(), torch.nn.Linear(nh, 1))

    def forward(s, x):
        h = s.a(x); p = h.mean(1, keepdim=True).expand_as(h); d = s.b(torch.cat([h, p], 2)).squeeze(2); return d - d.mean(1, keepdim=True)


def train(F, L, Y, ep, seed):
    torch.manual_seed(seed); net = Net(F.shape[2], int(arg['hidden'])); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.05); ok = torch.nonzero(Y >= 0).squeeze(1)
    for e in range(ep):
        if e in (ep * 6 // 10, ep * 85 // 100): opt.param_groups[0]['lr'] *= .4
        for idx in ok[torch.randperm(len(ok))].split(256):
            with torch.enable_grad(): d = net(F[idx]); loss = torch.nn.functional.cross_entropy(L[idx] + d, Y[idx]) + .01 * d.square().mean(); opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
    return net.eval()


def bits(L, d, Y, k):
    ok = Y >= 0; lp = torch.log_softmax(L[ok] + k * d[ok], 1); return (lp[torch.arange(int(ok.sum())), Y[ok]] / np.log(2)).clamp_min(-9), lp.argmax(1) == Y[ok]


B0, B1, R0, R1, CH = [], [], [], [], []
for j in range(4):
    tr = [i for i in range(4) if i != j]; w = A.fit(D, tr); P = [rows(D[i], w) for i in range(4)]; mu = np.concatenate([P[i][0].reshape(-1, P[i][0].shape[2]) for i in tr]).mean(0); sd = np.concatenate([P[i][0].reshape(-1, P[i][0].shape[2]) for i in tr]).std(0) + 1e-6
    T = [(torch.as_tensor(((f - mu) / sd).clip(-6, 6)), torch.as_tensor(l), torch.as_tensor(y)) for f, l, y in P]
    grid = [(e, k) for e in (6, 12, 24) for k in (.25, .5, 1.)]; sc = {g: [] for g in grid}
    for v in tr:                                                      # choose epochs and strength: each training recording held back in turn
        u = [i for i in tr if i != v]; Fc, Lc, Yc = [torch.cat([T[i][q] for i in u]) for q in range(3)]
        for e in (6, 12, 24):
            net = train(Fc, Lc, Yc, e, 0)
            with torch.no_grad(): d = net(T[v][0])
            for k in (.25, .5, 1.): sc[e, k].append(float(bits(T[v][1], d, T[v][2], k)[0].mean() - bits(T[v][1], d, T[v][2], 0.)[0].mean()))
    e, k = max(grid, key=lambda g: np.mean(sc[g])); gain = np.mean(sc[e, k]); k = k if gain > 0 else 0.; CH.append((e, k, round(float(gain), 4)))
    Fc, Lc, Yc = [torch.cat([T[i][q] for i in tr]) for q in range(3)]
    with torch.no_grad(): d = torch.stack([train(Fc, Lc, Yc, e, s)(T[j][0]) for s in range(int(arg['seeds']))]).mean(0)
    b0, r0 = bits(T[j][1], d, T[j][2], 0.); b1, r1 = bits(T[j][1], d, T[j][2], k); B0.append(b0.numpy()); B1.append(b1.numpy()); R0.append(r0.numpy()); R1.append(r1.numpy())
    print(f'recording {j + 1}: linear {b0.mean():+.4f} bits, {100 * r0.float().mean():.2f}% first | with the network (epochs {e}, strength {k}, gain when choosing {gain:+.4f}) {b1.mean():+.4f} bits, {100 * r1.float().mean():.2f}% first | {time.time() - t0:.0f} s', flush=True)
b0, b1, r0, r1 = [np.concatenate(v) for v in (B0, B1, R0, R1)]; db = b1 - b0; dr = r1.astype('f8') - r0
print(f'{m} {sp} feat={arg["feat"]}: linear {b0.mean():+.4f} bits, {100 * r0.mean():.2f}% first | network {b1.mean():+.4f} bits ({db.mean():+.4f} +- {db.std() / len(db)**.5:.4f}), {100 * r1.mean():.2f}% first ({100 * dr.mean():+.2f} +- {100 * dr.std() / len(dr)**.5:.2f} points) | choices {CH}', flush=True)
