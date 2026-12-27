"""EXP262: priorfit.py with richer properties. Which description of a practice picture predicts best how much it should count? TRAINING characters only.
sets:  s = the seven simple properties and squares; k = one number per sort of picture (kind); p = 40 principal components of the blurred picture and squares; h = row and column profiles (8 parts each) and squares
Penalty chosen inside the fitting half (its own two parts), judged on the other half.      usage: priorfit2.py enc pool weights out sets,sets,...  [temps=2.5,1.5]    writes imgw_{out}{set}_{0,1,all}.npy"""
import sys
import numpy as np
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
from dec import T, data
enc, pool, w0, out, sets = sys.argv[1:6]
arg = dict(a.split('=') for a in sys.argv[6:])
temps = dict(zip(('mice1', 'mice2'), [float(x) for x in arg.get('temps', '2.5,1.5').split(',')]))
dev, N = 'cuda' if torch.cuda.is_available() else 'cpu', 2748      # CUDA_VISIBLE_DEVICES='' runs it on the processor
z = np.load(T / f'{pool}.npz')
I, kind = z['images'], z['kind']
kw = np.array([float(x) for x in w0.split(',')])[kind]
use = np.flatnonzero(kw > 0)
S_, H_, B_ = [], [], []
for i in range(0, len(I), 16384):
    g = torch.as_tensor(I[i:i + 16384], device=dev)
    b = (g >= 128).float()
    col, row, a = b.sum(1), b.sum(2), torch.arange(20, 45, device=dev)
    pen = .02 * (a - 32).abs()
    c1, c0 = (col[:, 20:45] + pen).amin(1), (row[:, 20:45] + pen).amin(1)
    edge = (b[:, 1:] != b[:, :-1]).float().sum((1, 2)) + (b[:, :, 1:] != b[:, :, :-1]).float().sum((1, 2))
    S_.append(torch.stack([b.mean((1, 2)), (row > 0).float().sum(1), (col > 0).float().sum(1), c1.sqrt(), c0.sqrt(), edge / (b.sum((1, 2)) + 9).sqrt(), edge / (b.sum((1, 2)) + 9)], 1))
    H_.append(torch.cat([col[:, 8:56].view(-1, 8, 6).mean(2), row[:, 8:56].view(-1, 8, 6).mean(2)], 1))
    x = torch.nn.functional.avg_pool2d(torch.nn.functional.pad(g.float()[:, None], (2, 2, 2, 2)), 5, 2)[:, 0].flatten(1) / 255
    B_.append(x.float())
S_, H_, B_ = torch.cat(S_), torch.cat(H_), torch.cat(B_)
std = lambda F: ((F - F[:N].mean(0)) / F[:N].std(0)).clamp(-4, 4)
sq = lambda F: torch.cat([F, F**2 - 1], 1)
mu = B_[:N].float().mean(0)
V = torch.linalg.eigh(torch.cov((B_[:N].float() - mu).T))[1].flip(1)[:, :40]
PC = torch.cat([(q.float() - mu) @ V for q in B_.split(65536)])
K1 = torch.nn.functional.one_hot(torch.as_tensor(kind, device=dev).long(), int(kind.max()) + 1).float()
K1 = K1[:, torch.as_tensor(np.bincount(kind[use], minlength=int(kind.max()) + 1) > 0, device=dev)] * 1.5
BL = dict(s=sq(std(S_)), h=sq(std(H_)), p=sq(std(PC)), k=K1)
nB = torch.cat([(q.float() - q.float().mean(1, keepdim=True)) / (q.float().std(1, keepdim=True) * B_.shape[1]**.5 + 1e-6) for q in B_.split(65536)])
del B_, PC, H_
lw = torch.as_tensor(np.where(kw > 0, np.log(kw.clip(1e-30)), -1e9), device=dev, dtype=torch.float32)
E = {}
for m in ('mice1', 'mice2'):
    d = data(m, 6, enc, 300, .5, None, 'oofu')
    held = np.asarray(d['held'])
    A = torch.as_tensor(np.linalg.inv(d['H'] @ d['H'].T + np.diag(d['noise']**2 / 5)).astype('f4'), device=dev)
    P, Y = torch.as_tensor(d['P'], device=dev), torch.as_tensor(d['Y'][held], device=dev)
    XA = P @ A
    e = (Y @ XA.T - .5 * (XA * P).sum(1)) / temps[m]
    e[torch.arange(len(held)), torch.as_tensor(held, device=dev)] = -1e9
    e = e - e.amax(1, keepdim=True)
    top = (e + lw).topk(20000, 1)                                       # pictures far below the best never matter
    E[m] = (top.values - lw[top.indices], top.indices)
held_t = torch.as_tensor(held, device=dev)
half = torch.as_tensor(np.random.default_rng(262).permutation(len(held)) % 2, device=dev)      # the same halves as priorfit.py
H = [torch.nonzero(half == k)[:, 0] for k in (0, 1)]
LA = (.002, .01, .05, .2)


def gain(m, rows, l):
    return torch.logsumexp(E[m][0][rows] + l[E[m][1][rows]], 1) - torch.logsumexp(l, 0)


def fit(X, rows, lam):
    th = torch.zeros(X.shape[1], device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([th], max_iter=30, line_search_fn='strong_wolfe')
    def f():
        opt.zero_grad()
        l = lw + X @ th
        loss = -sum(gain(m, rows, l).mean() for m in E) / 2 + lam * (th**2).sum()
        loss.backward()
        return loss
    opt.step(f)
    return th.detach()


def judge(m, rows, l):
    with torch.no_grad():
        v, i = E[m][0][rows], E[m][1][rows]
        q = torch.softmax(v + l[i], 1)
        M = torch.stack([a @ nB[b].float() for a, b in zip(q, i)])
        t = nB[held_t[rows]].float()
        return gain(m, rows, l), (M * t).sum(1) / (M.norm(dim=1) * t.norm(dim=1)), 1 / (q**2).sum(1)


base = {m: [torch.cat(v) for v in zip(*[judge(m, H[k], lw) for k in (0, 1)])] for m in E}
print('base: similarity ' + ' / '.join(f'{float(base[m][1].mean()):.4f}' for m in E), flush=True)
for s in sets.split(','):
    X = torch.cat([BL[c] for c in s], 1)
    th, la = [], []
    for k in (0, 1):
        r = H[1 - k]
        a, b = r[::2], r[1::2]
        sc = []
        for lam in LA:
            t1, t2 = fit(X, a, lam), fit(X, b, lam)
            with torch.no_grad():
                sc.append(float(sum(gain(m, b, lw + X @ t1).mean() + gain(m, a, lw + X @ t2).mean() for m in E)))
        la.append(LA[int(np.argmax(sc))])
        th.append(fit(X, r, la[-1] / 2))
        np.save(T / f'imgw_{out}{s}_{k}.npy', (X @ th[k]).cpu().numpy())
    al = fit(X, torch.arange(len(held), device=dev), min(la) / 4)
    np.save(T / f'imgw_{out}{s}_all.npy', (X @ al).cpu().numpy())
    np.save(T / f'imgw_{out}{s}_half.npy', half.cpu().numpy())
    msg = f'{s:5s} {X.shape[1]:3d} numbers, penalties {la}, halves agree {float(torch.corrcoef(torch.stack([X @ th[0], X @ th[1]]))[0, 1]):.2f}'
    for m in E:
        r1 = [torch.cat(v) for v in zip(*[judge(m, H[k], lw + X @ th[k]) for k in (0, 1)])]
        dl, ds = r1[0] - base[m][0], r1[1] - base[m][1]
        n5 = len(dl)**.5
        msg += f' | {m} evidence {float(dl.mean()):+.3f} +- {float(dl.std()) / n5:.3f}, similarity {float(ds.mean()):+.4f} +- {float(ds.std()) / n5:.4f}, pictures {float(r1[2].median()):.0f}'
    print(msg, flush=True)
