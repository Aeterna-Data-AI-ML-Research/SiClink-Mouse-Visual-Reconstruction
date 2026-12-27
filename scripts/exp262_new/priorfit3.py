"""EXP262: picture weights learned straight for the similarity of the believed average picture to the true one (not for the evidence, which rises while the picture gets worse, priorfit2.py). TRAINING characters only.
log weight = weight of its sort + theta . properties (s: seven simple properties and squares; sk: also one number per sort), one temperature per mouse; two halves of the 343 check characters, each judged with the fit of the other half.
usage: priorfit3.py enc pool weights out _ [temps=2.5,1.5] [lams=]      writes imgw_{out}{set}{penalty}_{0,1}.npy"""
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
S_, B_ = [], []
for i in range(0, len(I), 8192):
    g = torch.as_tensor(I[i:i + 8192], device=dev)
    b = (g >= 128).float()
    col, row, a = b.sum(1), b.sum(2), torch.arange(20, 45, device=dev)
    pen = .02 * (a - 32).abs()
    c1, c0 = (col[:, 20:45] + pen).amin(1), (row[:, 20:45] + pen).amin(1)
    edge = (b[:, 1:] != b[:, :-1]).float().sum((1, 2)) + (b[:, :, 1:] != b[:, :, :-1]).float().sum((1, 2))
    S_.append(torch.stack([b.mean((1, 2)), (row > 0).float().sum(1), (col > 0).float().sum(1), c1.sqrt(), c0.sqrt(), edge / (b.sum((1, 2)) + 9).sqrt(), edge / (b.sum((1, 2)) + 9)], 1))
    x = torch.nn.functional.avg_pool2d(torch.nn.functional.pad(g.float()[:, None], (2, 2, 2, 2)), 5, 2)[:, 0].flatten(1) / 255
    x = x - x.mean(1, keepdim=True)
    B_.append((x / (x.norm(dim=1, keepdim=True) + 1e-6)).half())
S_, nB = torch.cat(S_), torch.cat(B_)
del B_
F_ = ((S_ - S_[:N].mean(0)) / S_[:N].std(0)).clamp(-4, 4)
X = torch.cat([F_, F_**2 - 1], 1)
nk = np.bincount(kind[use], minlength=int(kind.max()) + 1)
K1 = torch.nn.functional.one_hot(torch.as_tensor(kind, device=dev).long(), len(nk)).float()[:, torch.as_tensor(nk > 0, device=dev)]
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
    top = (e + lw).topk(int(arg.get('top', 2500)), 1)                                       # pictures far below the best never matter
    E[m] = (top.values - lw[top.indices], top.indices)
held_t = torch.as_tensor(held, device=dev)
half = torch.as_tensor(np.random.default_rng(262).permutation(len(held)) % 2, device=dev)      # the same halves as priorfit.py
H = [torch.nonzero(half == k)[:, 0] for k in (0, 1)]
TG = nB[held_t].float()
PB = {m: nB[E[m][1]] for m in E}                                         # [343, top, 1024] half precision


def sim(m, rows, XX, th, lt, back=0.):
    """similarity of the believed average picture and number of pictures; back > 0: adds the gradient of -back x mean similarity to th and lt (the pictures themselves are never kept for the gradient)"""
    v, i = E[m][0][rows], E[m][1][rows]
    q = torch.softmax(v * lt.exp() + lw[i] + (XX[i] * th).sum(2), 1)
    with torch.no_grad():
        M = torch.stack([a @ PB[m][r].float() for a, r in zip(q, rows)])
        n, t = M.norm(dim=1, keepdim=True) + 1e-6, TG[rows]
        c = (M * t).sum(1, keepdim=True) / n
        if back:
            gM = (t - c * M / n) / n
            gq = torch.stack([PB[m][r].float() @ a for a, r in zip(gM, rows)])
    if back:
        q.backward(-back * gq / len(rows))
    return c[:, 0], 1 / (q.detach()**2).sum(1)


def fit(XX, rows, lam, steps=60):
    """straight for the similarity: all characters of the half at once, Adam"""
    th = torch.zeros(XX.shape[1], device=dev, requires_grad=True)
    lt = {m: torch.zeros((), device=dev, requires_grad=True) for m in E}
    opt = torch.optim.Adam([dict(params=[th], lr=.05), dict(params=list(lt.values()), lr=.03)])
    for k in range(steps):
        opt.zero_grad()
        for m in E:
            sim(m, rows, XX, th, lt[m], back=.5)
            (lam / 2 * (th**2).sum()).backward()
        opt.step()
    return th.detach(), {m: v.detach() for m, v in lt.items()}


z0 = torch.zeros(X.shape[1], device=dev)
one = torch.zeros((), device=dev)
base = {m: torch.cat([sim(m, H[k], X, z0, one)[0] for k in (0, 1)]) for m in E}
print('base: similarity ' + ' / '.join(f'{float(base[m].mean()):.4f}' for m in E), flush=True)
P1 = [torch.as_tensor(np.load(T / f'imgw_p1_{k}.npy'), device=dev)[:, None] for k in (0, 1)]
r1 = {m: torch.cat([sim(m, H[k], P1[k], torch.ones(1, device=dev), one)[0] for k in (0, 1)]) for m in E}
print('p1:   similarity ' + ' / '.join(f'{float(r1[m].mean()):.4f}' for m in E), flush=True)
for name, XX in (('s', X), ('sk', torch.cat([X, K1], 1))):
    for lam in [float(v) for v in arg.get('lams', '.0003,.001,.003,.01').split(',')]:
        ft = [fit(XX, H[1 - k], lam) for k in (0, 1)]
        msg = f'{name} penalty {lam}: halves agree {float(torch.corrcoef(torch.stack([XX @ ft[0][0], XX @ ft[1][0]]))[0, 1]):.2f}'
        for m in E:
            a = [sim(m, H[k], XX, ft[k][0], ft[k][1][m]) for k in (0, 1)]
            s_, n_ = torch.cat([v[0] for v in a]), torch.cat([v[1] for v in a])
            d, d1 = s_ - base[m], s_ - r1[m]
            msg += f' | {m} {float(s_.mean()):.4f}, against base {float(d.mean()):+.4f} +- {float(d.std()) / len(d)**.5:.4f}, against p1 {float(d1.mean()):+.4f} +- {float(d1.std()) / len(d)**.5:.4f}, temperature {temps[m] / float(ft[0][1][m].exp()):.2f} / {temps[m] / float(ft[1][1][m].exp()):.2f}, pictures {float(n_.median()):.0f}'
        print(msg, flush=True)
        for k in (0, 1):
            np.save(T / f'imgw_{out}{name}{lam:g}_{k}.npy', (XX @ ft[k][0]).cpu().numpy())
