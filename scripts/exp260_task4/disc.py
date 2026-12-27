"""EXP260: second stage for a vision model (core.py): it learns to give the shown image more evidence than the most convincing wrong images. The same step helped the Task 3 networks most (8.54 -> 8.62 bits).
Characters of the check stay out of everything that is learned. Wrong images: practice images and other training characters that the first stage finds convincing for the same response, except near copies (overlap > .85).
Evidence of image x for a response y (mean of n random repeats): y'p/s - p'p/2s with s = noise / n + error size, first 300 directions of the predictions.
The error size per direction (smoothed over 21 directions) comes from the check characters and is the same for all models compared here, so only differences between models count.
Judged on the 343 check characters against all images of pool.npz: bits, and similarity (blurred correlation) of the believed images to the true one.
writes core_{tag}.pt      usage: disc.py from=u1 tag=v1 [steps=400] [bs=40] [neg=5] [lr=3e-4] [mse=1] [drop=.2] [wd=.3] [part=0]      the weights are averaged over the second half
       disc.py judge=u1,u2+v1,v2      only judges averages of models (sets joined by +)"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_blocks as B
import v10_encoder as E
import arch
T, dev, t0, N, M = Path('/tmp/siclink260'), ('cuda' if torch.cuda.is_available() else 'mps'), time.time(), 2748, 300
arg = dict(a.split('=') for a in sys.argv[1:])
src, tag, steps, bs, nn_, lr, wm = arg.get('from', 'u1'), arg.get('tag', ''), int(arg.get('steps', 400)), int(arg.get('bs', 40)), int(arg.get('neg', 5)), float(arg.get('lr', 3e-4)), float(arg.get('mse', 1))
torch.manual_seed(int(arg.get('seed', 0)))
rng = np.random.default_rng(int(arg.get('seed', 0)))
z = np.load(T / 'poolo.npz')                                                 # kind 9: contains a half of a check character
img = z['images'][z['kind'] < 9]
if int(arg.get('small', 0)):
    img = np.concatenate([img[:N], img[N::12]])
part = int(arg.get('part', 0))                                               # 1-7: another eighth stays out (for r1-r7), -1: nothing stays out (final models; the judgement is then meaningless)
te = np.array_split(np.random.default_rng(9).permutation(N), 8)[part] if part > 0 else np.random.default_rng(9).permutation(N)[:N // 8]
tr = np.setdiff1d(np.arange(N), te) if part >= 0 else np.arange(N)
rec = [('mice1', s, f'mice1_{s + 1}') for s in range(4)] + [('mice2', s, f'mice2_{s + 1}') for s in range(4)] + [('m16', 0, 'mice1_6'), ('m26', 0, 'mice2_6')]
Y = {f: np.load(T / f'f_{f}.npz')['tr'].astype('f4') for _, _, f in rec}
W = {}
for g in ('mice1', 'mice2', 'm16', 'm26'):
    r = []
    for h, _, f in rec:
        if h == g:
            y = Y[f]
            r.append(((y - y.mean(1, keepdims=True)) * np.sqrt(y.shape[1] / (y.shape[1] - 1))).reshape(-1, y.shape[2])[::2 if len(g) == 5 else 1])
    W[g] = E.compute_whitener(np.concatenate(r), alpha=.45)


def load(tag):
    """front end and network of core_{tag}.pt, whatever its visual part is (arch.py)"""
    fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(dev)
    wt = torch.load(T / f'core_{tag}.pt')
    fc, cc, rk = wt['readouts.m16.fine_w'].shape[1], wt['readouts.m16.feat_w'].shape[1], wt['readouts.m16.feat_w'].shape[2]
    if 'core.stage1.0.weight' in wt and wt['core.stage1.0.weight'].shape[1] == fe.out_ch + 2:
        fe = arch.Dist(fe).to(dev)
    q = E.V6CrossMouseModel({'mice1': (134, 12, 4), 'mice2': (78, 12, 4), 'm16': (125, 12, 1), 'm26': (68, 12, 1)}, in_ch=fe.out_ch, use_sp_resid=True, fine_ch=fc, core_ch=cc, temp_rank=rk).to(dev)
    if arch.kind(wt):
        fe, q.core = arch.Mean().to(dev), arch.build(arch.kind(wt), fc, cc).to(dev)
    q.load_state_dict({k: v.to(dev) for k, v in wt.items()})
    return fe, q


fe, q = load(src)
X = torch.as_tensor(img, device=dev)
new = ('mice1_6', 'mice2_6')


def predict(only):
    q.eval()
    o = {f: [] for f in only}
    with torch.no_grad():
        for i in range(0, len(X), 400):
            a, b = q.core(fe(X[i:i + 400].float()[:, None] / 255))
            for g, s, f in rec:
                if f in o:
                    o[f].append(q.readouts[g].forward_single(a, b, sess_idx=s).flatten(1))
    return {f: torch.cat(v) for f, v in o.items()}


keep, X = X, X[:N]
P1 = predict([f for _, _, f in rec])
X = keep
G, D = {f: g for g, _, f in rec}, {}
for f in Y:                                                                  # directions, measured trials and error sizes per recording
    A = torch.as_tensor(W[G[f]], device=dev).float()
    p = P1[f] @ A
    c = p.mean(0)
    V = torch.linalg.eigh(torch.cov((p - c).T).cpu())[1].flip(1)[:, :M].to(dev)
    y = (torch.as_tensor(Y[f], device=dev) @ A - c) @ V                      # [character, repeat, M]
    p = (p - c) @ V
    k = torch.as_tensor(te, device=dev)
    nv = ((y - y.mean(1, keepdim=True))**2).sum((0, 1)) / (N * (y.shape[1] - 1))
    e = (((y[k].mean(1) - p[k])**2).mean(0) - nv / y.shape[1]).clamp_min(.01)
    e = F.conv1d(F.pad(e[None, None], (10, 10), mode='replicate'), torch.ones(1, 1, 21, device=dev) / 21)[0, 0]
    D[f] = dict(A=A @ V, c=c @ V, y=y, nv=nv, e=e)
del P1, Y


def proj(f, p):
    return p @ D[f]['A'] - D[f]['c']


def evidence(f, y, p, n):
    """y [b, M], p [images, M] -> [b, images]"""
    s = D[f]['nv'] / n + D[f]['e']
    return (y / s) @ p.T - .5 * (p * p / s).sum(1)


f_ = (X >= 128).flatten(1).float()
ink = f_.sum(1)
g1 = torch.exp(-.5 * (torch.arange(-4, 5, device=dev) / 1.5)**2)
g1 = g1 / g1.sum()
bl = []
for i in range(0, len(X), 4000):
    x = X[i:i + 4000].float()[:, None] / 255
    bl.append(F.avg_pool2d(F.conv2d(F.conv2d(x, g1[None, None, :, None], padding=(4, 0)), g1[None, None, None], padding=(0, 4)), 2).flatten(1))
bl = torch.cat(bl)
bl = F.normalize(bl - bl.mean(0), dim=1)


def judge(P):
    r = []
    k = torch.as_tensor(te, device=dev)
    ok = torch.ones(len(X), dtype=torch.bool, device=dev)
    ok[k] = False                                                            # the other check characters are not candidates
    for f in new:
        d = D[f]
        p = proj(f, P[f])
        L = evidence(f, d['y'][k].mean(1), p, d['y'].shape[1])
        own = L[torch.arange(len(k)), k]
        L, sim, best = L[:, ok], bl[k] @ bl[ok].T, []
        for t in (1., 1.5, 2., 2.5, 3.5, 5.):
            lp = own / t - torch.logsumexp(torch.cat([own[:, None], L], 1) / t, 1)
            best.append((float(lp.mean()) / np.log(2), float((torch.softmax(L / t, 1) * sim).sum(1).mean()), t))
        a, b = max(best), max(best, key=lambda v: v[1])
        err = float(((d['y'][k].mean(1) - p[k])**2).sum(1).mean())
        r.append(f'{f}: log2 p(true) {a[0]:.3f} (T {a[2]}), similarity of believed images {b[1]:.4f} (T {b[2]}), true first {float((own > L.max(1)[0]).float().mean()):.3f}, squared error {err:.2f}')
    return ' | '.join(r)


if 'judge' in arg:
    for grp in arg['judge'].split('+'):
        P = None
        for t in grp.split(','):
            fe, q = load(t)
            o = predict(new)
            P = o if P is None else {f: P[f] + o[f] for f in o}
        print(grp, judge({f: p / len(grp.split(',')) for f, p in P.items()}), f'| {time.time() - t0:.0f}s', flush=True)
    sys.exit()
P = predict(new)
print('start', judge(P), f'| {time.time() - t0:.0f}s', flush=True)
trt = torch.as_tensor(tr, device=dev)
cand = torch.ones(len(X), dtype=torch.bool, device=dev)
if part >= 0:
    cand[torch.as_tensor(te, device=dev)] = False
hard = {}
for f in new:                                                                # 48 convincing wrong practice images and 16 wrong characters for every training character
    d, h, p = D[f], [], proj(f, P[f])
    for i in range(0, len(tr), 200):
        k = trt[i:i + 200]
        L = evidence(f, d['y'][k].mean(1), p, d['y'].shape[1])
        both = f_[k] @ f_.T
        near = both / (ink[k][:, None] + ink[None] - both).clamp_min(1) > .85
        L = L.masked_fill(near | ~cand[None], -1e9)
        h.append(torch.cat([L[:, N:].topk(48, 1)[1] + N, L[:, :N].topk(16, 1)[1]], 1))
    hard[f] = torch.cat(h)
del P, f_
print(f'wrong images chosen | {time.time() - t0:.0f}s', flush=True)
lt = {f: torch.zeros((), device=dev, requires_grad=True) for f in D}
opt = torch.optim.AdamW([dict(params=q.parameters(), lr=lr, weight_decay=float(arg.get('wd', .3))), dict(params=list(lt.values()), lr=1e-2, weight_decay=0.)])
sch = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, 1e-2], total_steps=steps, pct_start=.1)
wr = {f: (2.5 if f in new else .5) for f in D}
every, run = int(arg.get('every', 100)), []
order = np.concatenate([rng.permutation(len(tr)) for _ in range(steps * bs // len(tr) + 1)])
at = torch.arange(bs, device=dev)
drop, ema = float(arg.get('drop', .2)), None
for i in range(steps):
    q.train()
    k = torch.as_tensor(order[i * bs:(i + 1) * bs], device=dev)
    ch = trt[k]
    neg = torch.cat([hard[f][k].gather(1, torch.randint(0, 64, (bs, nn_), device=dev)).flatten() for f in new])
    u = torch.cat([ch, neg])
    jy, jx = (torch.randint(-1, 2, (1,), device=dev).float().expand(len(u)) for _ in range(2))      # the same small shift for all, so that it gives nothing away
    a, b = q.core(fe(B.warp_raw_bicubic(X[u].float()[:, None] / 255, jy, jx)))
    if drop:
        a = F.dropout2d(a, drop)
        b = b * (torch.rand(len(b), b.shape[1], 1, device=dev) > drop) / (1 - drop)
    same = u[None] == ch[:, None]
    same[at, at] = False
    loss, hit = 0., 0.
    for g, s, f in rec:
        d = D[f]
        p = proj(f, q.readouts[g].forward_single(a, b, sess_idx=s).flatten(1))
        K = d['y'].shape[1]
        n = int(torch.randint(1, K + 1, (1,)))
        y = d['y'][ch][:, torch.randperm(K, device=dev)[:n]].mean(1)
        L = (evidence(f, y, p, n) * torch.exp(lt[f])).masked_fill(same, -1e9)
        ce = -torch.log_softmax(L, 1)[at, at].mean()
        sq = ((d['y'][ch].mean(1) - p[:bs])**2 / (d['nv'] / K + d['e'])).sum(1).mean() / M
        loss = loss + wr[f] / 9 * (ce + wm * sq * K)
        if f in new:
            hit = hit + (L.argmax(1) == at).float().mean() / 2
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q.parameters(), 2.)
    opt.step()
    sch.step()
    if i >= steps // 2:
        with torch.no_grad():
            v = [x.detach() for x in q.state_dict().values()]
            n_ = i - steps // 2 + 1
            ema = [x.clone() for x in v] if ema is None else [x + (y_ - x) / n_ if y_.is_floating_point() else y_.clone() for x, y_ in zip(ema, v)]
    run.append((float(loss.detach()), float(hit)))
    if (i + 1) % every == 0 or i + 1 == steps:
        P = predict(new)
        l_, h_ = np.mean(run[-50:], 0)
        print(f'{tag} step {i + 1}: loss {l_:.3f}, training characters first {h_:.3f}, scale {float(torch.exp(lt["mice1_6"])):.2f} {float(torch.exp(lt["mice2_6"])):.2f} | {judge(P)} | {time.time() - t0:.0f}s', flush=True)
        torch.save({k_: v.cpu() for k_, v in q.state_dict().items()}, T / f'core_{tag}.pt')
q.load_state_dict(dict(zip(q.state_dict().keys(), ema)))
print(f'{tag} averaged weights | {judge(predict(new))} | {time.time() - t0:.0f}s', flush=True)
torch.save({k_: v.cpu() for k_, v in q.state_dict().items()}, T / f'core_{tag}.pt')
