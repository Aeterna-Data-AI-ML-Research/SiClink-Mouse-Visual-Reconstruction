"""EXP262: how much should each practice picture count? A prior over simple properties of a picture, learned from TRAINING characters only (343 check characters no model saw, 5 repeats, own picture left out). No test recordings.
log weight = weight of its kind + theta . properties; properties (standardised, with squares): ink, height, width, ink on the emptiest middle column / row, outline length, number of crossings.
theta maximises the probability of the measured responses, sum over characters and both mice of log sum_i w_i exp(evidence_i / temperature) - log sum_i w_i, with a penalty; two halves of the check characters: each half is judged with the theta of the other half.
usage: priorfit.py enc pool weights out [temps=2.5,1.5]     writes imgw_{out}_{0,1,all}.npy (0: fitted on half 1, to be judged on half 0)"""
import sys
import numpy as np
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
from dec import T, data
enc, pool, w0, out = sys.argv[1:5]
arg = dict(a.split('=') for a in sys.argv[5:])
temps = dict(zip(('mice1', 'mice2'), [float(x) for x in arg.get('temps', '2.5,1.5').split(',')]))
dev = 'cuda'
z = np.load(T / f'{pool}.npz')
I, kind = z['images'], z['kind']
kw = np.array([float(x) for x in w0.split(',')])[kind]
F_, B_ = [], []
for i in range(0, len(I), 16384):
    g = torch.as_tensor(I[i:i + 16384], device=dev)
    b = (g >= 128).float()
    col, row, a = b.sum(1), b.sum(2), torch.arange(20, 45, device=dev)
    pen = .02 * (a - 32).abs()
    c1, c0 = (col[:, 20:45] + pen).amin(1), (row[:, 20:45] + pen).amin(1)
    edge = (b[:, 1:] != b[:, :-1]).float().sum((1, 2)) + (b[:, :, 1:] != b[:, :, :-1]).float().sum((1, 2))
    F_.append(torch.stack([b.mean((1, 2)), (row > 0).float().sum(1), (col > 0).float().sum(1), c1.sqrt(), c0.sqrt(), edge / (b.sum((1, 2)) + 9).sqrt(), edge / (b.sum((1, 2)) + 9)], 1))
    x = torch.nn.functional.avg_pool2d(torch.nn.functional.pad(g.float()[:, None], (2, 2, 2, 2)), 5, 2)[:, 0].flatten(1)      # blurred picture for the stand-in of the score
    x = x - x.mean(1, keepdim=True)
    B_.append((x / (x.norm(dim=1, keepdim=True) + 1e-6)).half())
F_, B_ = torch.cat(F_), torch.cat(B_)
names = ['ink', 'height', 'width', 'column cut', 'row cut', 'outline', 'outline/ink']
f0 = F_[:2748]
F_ = ((F_ - f0.mean(0)) / f0.std(0)).clamp(-4, 4)
X = torch.cat([F_, F_**2 - 1], 1)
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
    E[m] = e - e.amax(1, keepdim=True)
held_t = torch.as_tensor(held, device=dev)
half = torch.as_tensor(np.random.default_rng(262).permutation(len(held)) % 2, device=dev)


def fit(rows, lam=.02):
    th = torch.zeros(X.shape[1], device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([th], max_iter=40, line_search_fn='strong_wolfe')
    def f():
        opt.zero_grad()
        l = lw + X @ th
        loss = -sum((torch.logsumexp(E[m][rows] + l, 1) - torch.logsumexp(l, 0)).mean() for m in E) / 2 + lam * (th**2).sum()
        loss.backward()
        return loss
    opt.step(f)
    return th.detach()


def judge(m, rows, l):
    with torch.no_grad():
        q = torch.softmax(E[m][rows] + l, 1)
        M = torch.cat([a @ B_.float() for a in q.split(64)])
        t = B_[held_t[rows]].float()
        return torch.logsumexp(E[m][rows] + l, 1) - torch.logsumexp(l, 0), (M * t).sum(1) / M.norm(dim=1), 1 / (q**2).sum(1)


H = [torch.nonzero(half == k)[:, 0] for k in (0, 1)]
th = [fit(H[1]), fit(H[0])]
for k in (0, 1):
    np.save(T / f'imgw_{out}_{k}.npy', (X @ th[k]).cpu().numpy())
al = fit(torch.arange(len(held), device=dev))
np.save(T / f'imgw_{out}_all.npy', (X @ al).cpu().numpy())
np.save(T / f'imgw_{out}_half.npy', half.cpu().numpy())
print('theta (all): ' + ', '.join(f'{n} {float(a):+.2f} {float(b):+.2f}^2' for n, a, b in zip(names, al[:7], al[7:])))
print(f'agreement of the two halves: correlation of the log weights over the pictures {float(torch.corrcoef(torch.stack([X @ th[0], X @ th[1]]))[0, 1]):.2f}')
for m in E:
    r0, r1 = [torch.cat(v) for v in zip(*[judge(m, H[k], lw) for k in (0, 1)])], [torch.cat(v) for v in zip(*[judge(m, H[k], lw + X @ th[k]) for k in (0, 1)])]
    dl, ds = r1[0] - r0[0], r1[1] - r0[1]
    print(f'{m}, judged on the other half: evidence per character {float(dl.mean()):+.3f} +- {float(dl.std() / len(dl)**.5):.3f} nats | similarity of the believed average picture {float(r0[1].mean()):.4f} -> {float(r1[1].mean()):.4f} ({float(ds.mean()):+.4f} +- {float(ds.std() / len(ds)**.5):.4f}) | effective pictures {float(r0[2].median()):.0f} -> {float(r1[2].median()):.0f}', flush=True)
