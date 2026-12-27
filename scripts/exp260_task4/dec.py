"""EXP260: response -> image. A network that draws, trained on simulated responses (enc.py) to the practice images (pool.py); it never sees a test sample.
The simulated response = calibrated prediction + model error + trial noise of n repeats. The error of the predictions is measured on training characters that enc.py never used;
these characters are also left out here, so that they can serve as a second check (measured responses, 4 or 5 repeats).
Loss: cross-entropy, then the OCF itself in the cheaper differentiable form of EXP252 (shifts only; reported scores use the official scorer).
Rehearsal (recordings 1-4): the score on the 340 Task 1 characters is printed; they are not in the practice images and not used for any choice inside this script.
writes /tmp/siclink260/d_{mouse}_{recording}{tag}.npz: te [glyphs, 64, 64] 0..1, held
usage: dec.py mouse recording [enc=] [steps=4000] [bs=96] [M=500] [w=1] [real=0] [kinds=1,1,1,.5] [seed=0] [tag=]"""
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
T = Path('/tmp/siclink260')


def data(m, j, enc, M, shr=.5, fit=None, oof=False):
    """shr: weight of the diagonal in the error covariance; fit: positions among the kept-out characters used for slopes and errors (default all)"""
    f, e = np.load(T / f'f_{m}_{j}.npz'), np.load(T / f'e_{m}_{j}{enc}.npz')
    W, held, tr = e['W'], e['held'], f['tr']
    every, held = held, held if fit is None else held[fit]
    K = tr.shape[1]
    P = e['pred'].astype('f4') @ W
    c = P[:2748].mean(0)
    S3 = np.cov((P[::3] - c).T)
    import torch
    if torch.cuda.is_available():                                     # the same directions, 100 times faster than on a slow processor (EXP262)
        ev, V = (x.cpu().numpy() for x in torch.linalg.eigh(torch.as_tensor(S3, device='cuda')))
    else:
        ev, V = np.linalg.eigh(S3)
    V = np.ascontiguousarray(V[:, ::-1][:, :M])                        # a reversed view would be multiplied without the fast library: 44 s instead of 0.3 s
    tr = tr.astype('f4')
    te = f['te'].mean(1) if 'te' in f.files else np.zeros((1, W.shape[0]), 'f4')      # the rented machine gets no test recordings
    Y, Q, P = (tr.mean(1) @ W - c) @ V, (te @ W - c) @ V, (P - c) @ V
    a, b = P[held], Y[held]
    if oof:                                                           # slopes and errors from characters that are NOT scored later, each predicted by a model that never saw it (job5.sh)
        o = np.load(T / f"{'oof' if oof is True else oof}_{m}.npz")
        i = np.setdiff1d(o['ids'], every)
        held = i
        a, b = (o['pred'][np.searchsorted(o['ids'], i)].astype('f4') @ W - c) @ V, Y[i]
    am, bm = a.mean(0), b.mean(0)
    cov, var = ((a - am) * (b - bm)).mean(0), ((a - am)**2).mean(0)
    k = 30 / len(held)                                                # slopes are pulled towards the common slope
    g0 = cov.sum() / var.sum()
    g = np.clip((cov + k * var.mean() * g0) / (var + k * var.mean()), 0, 1.5)
    r = b - bm - g * (a - am)
    rn = ((tr[held] - tr[held].mean(1, keepdims=True)) @ W @ V).reshape(-1, V.shape[1])
    noise = (rn**2).sum(0) / (len(held) * (K - 1))                    # variance of one trial per direction
    C = r.T @ r / len(held)
    C = (1 - shr) * C + shr * np.diag(np.diag(C))
    C = C - np.diag(noise / K)                                        # model error alone
    l, B = np.linalg.eigh(C)
    H = B * np.sqrt(l.clip(1e-4))
    print(f'{m} {j}: common slope {g0:.2f}, variance per direction, first 5 and mean: predictions {(g * g * var)[:5].round(2)} {(g * g * var).mean():.3f}, '
          f'model error {np.diag(C)[:5].round(2)} {np.diag(C).mean():.3f}, noise of 20 trials {(noise / 20).mean():.3f}', flush=True)
    d_ = dict(res=(r * 1.).astype('f4'), lin=((W @ V) * g).astype('f4'), off=(bm - g * (am + c @ V)).astype('f4'))      # P = predicted responses @ lin + off
    s = np.sqrt((g * g * var + np.diag(C).clip(0) + noise / 20)).clip(.15)
    return dict(P=(g * (P - am) + bm).astype('f4'), H=H.astype('f4'), noise=np.sqrt(noise).astype('f4'), Y=Y.astype('f4'), Q=Q.astype('f4'), s=s.astype('f4'), held=every, K=K, one=((tr @ W - c) @ V).astype('f4'), **d_)


def official(jobs):
    import ocfdiff
    return ocfdiff.official(jobs)


def main():
    import torch
    from torch import nn
    from torch.nn import functional as F
    from ocfdiff import PAD, SH, fields, filt, unit
    m, j = sys.argv[1], int(sys.argv[2])
    arg = dict(a.split('=') for a in sys.argv[3:])
    steps, bs, M, w, real, seed, tag = int(arg.get('steps', 4000)), int(arg.get('bs', 96)), int(arg.get('M', 500)), float(arg.get('w', 1)), float(arg.get('real', 0)), int(arg.get('seed', 0)), arg.get('tag', '')
    kinds = [float(x) for x in arg.get('kinds', '1,1,1,.5').split(',')]
    DEV, t0 = ('cuda' if torch.cuda.is_available() else 'mps'), time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = data(m, j, arg.get('enc', ''), M)
    p = np.load(T / 'pool.npz')
    img, kind = p['images'], p['kind']
    use = np.array(kinds)[kind]
    use[d['held']] = 0                                                # characters kept for the check
    M = d['P'].shape[1]
    pr = use / use.sum()
    t = {k: torch.as_tensor(d[k], device=DEV) for k in ('H', 'noise', 's')}
    seen = np.setdiff1d(np.arange(2748), d['held'])

    def fast_ocf(q, y):
        """q [B, 64, 64] differentiable, y binary targets: OCF with the best of 25 shifts, no rotation or warp"""
        B = len(q)
        a_ = F.pad(q, (PAD,) * 4)
        L = a_.shape[-1]
        with torch.no_grad():
            z = F.pad(y, (PAD + 3,) * 4)
            u, v = unit(a_), unit(z[:, 1:-1, 1:-1])
            k = torch.stack([(u - v[:, 2 - yy:2 - yy + L, 2 - x:2 - x + L]).abs().sum((-2, -1)) for yy, x in SH], -1).argmin(1)
            o = torch.tensor(SH, device=DEV)[k]
            g = torch.arange(L + 2, device=DEV)[None] + 2
            z = z[torch.arange(B, device=DEV)[:, None, None], (g - o[:, :1])[:, :, None], (g - o[:, 1:])[:, None]]
        num = den = 0.
        for s in (1, 2, 4):
            f = fields(a_, s)
            e = filt(f.square().sum(1), 2).clamp_min(1e-12)
            with torch.no_grad():
                h = fields(z, s)
                b = filt(h.square().sum(1), 2).clamp_min(0)
            c = torch.stack([(f * h[..., yy:yy + L, x:x + L]).sum(1) for yy in range(3) for x in range(3)], 1)
            dd = torch.stack([b[..., yy:yy + L, x:x + L] for yy in range(3) for x in range(3)], 1)
            c = filt(c, 2).clamp_min(0)
            ag = (c.square() / (e[:, None] * dd).clamp_min(1e-12)).amax(1).clamp_max(1)
            bb = b[:, 1:-1, 1:-1]
            sh = torch.minimum(e, bb) * ag
            num, den = num + sh.sum((-2, -1)), den + (e + bb - sh).sum((-2, -1))
        return 100 * num / den.clamp_min(1e-12)

    class Res(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.f = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1))

        def forward(self, x):
            return x + self.f(x)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            c = [int(v * w) // 8 * 8 for v in (128, 96, 64, 48)]
            self.c = c
            self.a = nn.Sequential(nn.Linear(M, 1536), nn.GELU(), nn.Dropout(.1), nn.Linear(1536, c[0] * 64))
            up = lambda i, o: nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear'), nn.Conv2d(i, o, 3, padding=1), Res(o), Res(o))
            self.b = nn.Sequential(Res(c[0]), Res(c[0]), up(c[0], c[1]), up(c[1], c[2]), up(c[2], c[3]), nn.GroupNorm(8, c[3]), nn.GELU(), nn.Conv2d(c[3], 1, 3, padding=1))

        def forward(self, x):
            return self.b(self.a(x).reshape(len(x), self.c[0], 8, 8))[:, 0]
    net = Net().to(DEV)
    print('parameters', sum(v.numel() for v in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=steps, pct_start=.1)
    order = rng.choice(len(img), steps * bs, p=pr)
    ema, tot = None, []
    for i in range(steps):
        k = order[i * bs:(i + 1) * bs]
        x = torch.as_tensor(d['P'][k], device=DEV)
        nn_ = torch.as_tensor(rng.choice([10, 20, 40], bs, p=[.2, .6, .2]).astype('f4'), device=DEV)[:, None]
        x = x + torch.randn(bs, M, device=DEV) @ t['H'].T + torch.randn(bs, M, device=DEV) * t['noise'] / nn_.sqrt()
        if real > 0:                                                  # a share of measured responses of the known characters
            n_ = int(bs * real)
            k = k.copy()
            k[:n_] = rng.choice(seen, n_)
            x[:n_] = torch.as_tensor(d['Y'][k[:n_]], device=DEV) + torch.randn(n_, M, device=DEV) * t['noise'] * .1
        y = torch.as_tensor((img[k] >= 128).astype('f4'), device=DEV)
        z = net(x / t['s'])
        a = min(1., max(0., (i / steps - .15) / .2))                  # cross-entropy first, then the OCF
        loss = (1 - .9 * a) * F.binary_cross_entropy_with_logits(z, y)
        if a > 0:
            loss = loss + a * (1 - fast_ocf(torch.sigmoid(z), y).mean() / 100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sch.step()
        if i % 25 == 0:
            tot.append(float(loss.detach()))
        if i >= .6 * steps:
            with torch.no_grad():
                s = [v.detach() for v in net.parameters()]
                ema = [v.clone() for v in s] if ema is None else [e.mul_(.995).add_(v, alpha=.005) for e, v in zip(ema, s)]
        if i % (steps // 8) == steps // 8 - 1:
            print(f'{m} {j}{tag} step {i + 1}: loss {np.mean(tot[-8:]):.4f} | {time.time() - t0:.0f}s', flush=True)
    with torch.no_grad():
        for v, e in zip(net.parameters(), ema):
            v.copy_(e)
    net.eval()

    def draw(x):
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(net(torch.as_tensor(x[i:i + 64], device=DEV) / t['s'])).cpu().numpy() for i in range(0, len(x), 64)])
    te, he = draw(d['Q']), draw(d['Y'][d['held']])
    v = rng.choice(np.flatnonzero(use > 0), 256, p=pr[use > 0])
    x = d['P'][v] + rng.normal(size=(256, M)).astype('f4') @ d['H'].T + rng.normal(size=(256, M)).astype('f4') * d['noise'] / 20**.5
    si = draw(x.astype('f4'))
    np.savez_compressed(T / f'd_{m}_{j}{tag}.npz', te=te, held=he, held_ids=d['held'])
    torch.save({k: q.cpu() for k, q in net.state_dict().items()}, T / f'd_{m}_{j}{tag}.pt')
    sets = [('simulated, 20 repeats', si[:120], img[v[:120]]), (f"known characters kept out, {d['K']} real repeats", he[::3], img[d['held'][::3]])]
    if j < 6:
        t1 = np.load(R / 'runs/exp257_t1_clean/t1_order.npz')
        truth = t1['images'][t1['top'][(0 if m == 'mice1' else 4) + j - 1]]
        sets.append(('REHEARSAL: unseen characters, 20 real repeats', te[::2], truth[::2]))
    jobs = [((np.round(a[i::2] * 255) / 255).astype('f4'), (b[i::2] >= 128).astype('f4')) for _, a, b in sets for i in range(2)]
    with mp.get_context('spawn').Pool(4) as q:
        o = q.map(official, jobs, chunksize=1)
    for i, (n_, _, _) in enumerate(sets):
        s = np.concatenate(o[2 * i:2 * i + 2])
        print(f'{m} {j}{tag} {n_}: OCF {s.mean():.2f} +- {s.std() / len(s)**.5:.2f} | {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
