"""EXP260: response -> image, second version. A U-Net that starts from sketches instead of drawing from nothing:
 (1) the best linear drawing for simulated responses, (2) the average practice image under the posterior (two temperatures), (3) the practice image that explains the response best,
 and gets the response itself at 8 x 8. In training the target is never among the practice images it is compared with. Everything else as in dec.py (simulated responses only, error model, kept-out characters).
Rehearsal: recordings 1-4 have the test shapes in a block of their own (drift.py), the new session has them mixed with the training characters. fix=1 removes the average difference between
measured and predicted responses of the block, computed with the true names: one vector for 340 shapes, to imitate a session without that drift. It is never used for recording 6.
writes /tmp/siclink260/d_{mouse}_{recording}{tag}.npz
usage: dec2.py mouse recording [enc=_r] [steps=2000] [bs=48] [M=300] [kinds=1,1,1,.5] [bce=.25] [seed=0] [fix=0] [tag=] [load=0] [pool=4] [images=pool] [oof=0] [shr=.5] [boot=0] [rep=20] [real=0]
real: share of the training examples that are measured responses of known characters (never the check characters), averages of rep repeats at most, with a little extra noise
rf=1 (outside suggestion D): the activity of every neuron (early and late part), spread over its own receptive field (measured on the response model), as extra input at 16 x 16
rep: repeats per shape the network is made for (5 for the check characters, 20 for the real shapes)
oof=1: error model from characters that are not scored (dec.data); oof=NAME: from NAME_{mouse}.npz. boot=share of the training examples with the measured error of a random character instead of a Gaussian one
load=1: no training, uses the network trained elsewhere (d_{mouse}_{recording}{tag}.pt) to draw the test shapes on this computer"""
import multiprocessing as mp
import sys
import time
import numpy as np
from dec import R, T, data, official


def main():
    import torch
    from torch import nn
    from torch.nn import functional as F
    from ocfdiff import PAD, SH, fields, filt, unit
    m, j = sys.argv[1], int(sys.argv[2])
    arg = dict(a.split('=') for a in sys.argv[3:])
    steps, bs, M, seed, tag, bce, fix = int(arg.get('steps', 2000)), int(arg.get('bs', 48)), int(arg.get('M', 300)), int(arg.get('seed', 0)), arg.get('tag', ''), float(arg.get('bce', .25)), int(arg.get('fix', 0))
    kinds = [float(x) for x in arg.get('kinds', '1,1,1,.5').split(',')]
    enc = arg.get('enc', '_r')
    DEV, t0 = ('cuda' if torch.cuda.is_available() else 'mps'), time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rep = int(arg.get('rep', 20))
    oof, shr = arg.get('oof', '0'), float(arg.get('shr', .5))
    d = data(m, j, enc, M, shr, None, {'0': False, '1': True}.get(oof, oof))
    if fix:
        assert j < 6
        d['Q'] = d['Q'] - np.load(T / f'shift_{m}_{j}{enc}.npy')[:M]
    p = np.load(T / f"{arg.get('images', 'pool')}.npz")
    img, kind = p['images'], p['kind']
    use = np.array(kinds)[kind]
    use[d['held']] = 0
    pr = use / use.sum()
    N = len(img)
    S = d['H'] @ d['H'].T + np.diag(d['noise']**2 / rep)
    L = np.linalg.cholesky(np.linalg.inv(S.astype('f8'))).astype('f4')                    # turns the total error into white noise
    X = d['P'] @ L
    mu = X[use > 0].mean(0)
    X = (X - mu).astype('f4')
    white = lambda q: ((q @ L) - mu).astype('f4')
    bi = (img >= 128).astype('f4').reshape(N, -1)
    w = np.flatnonzero(use > 0)
    G = X[w].T @ X[w] / len(w) + np.eye(M)                                                # simulated responses = prediction + white noise
    y0 = bi[w].mean(0)
    lin = np.linalg.solve(G, X[w].T @ (bi[w] - y0) / len(w)).astype('f4')                 # [M, 4096]
    rf = int(arg.get('rf', 0))
    if rf:
        i_ = np.sort(rng.choice(w, 20000, replace=False))
        R_ = np.load(T / f'e_{m}_{j}{enc}.npz')['pred'][i_].astype('f4').reshape(len(i_), -1, 12)
        R_ = np.concatenate([R_[:, :, 2:6].mean(2), R_[:, :, 6:].mean(2)], 1)
        R_ = (R_ - R_.mean(0)) / R_.std(0).clip(1e-6)
        act = np.linalg.solve(X[i_].T @ X[i_] / len(i_) + .05 * np.eye(M), X[i_].T @ R_ / len(i_)).astype('f4')          # [M, neurons x 2]
        f_ = F.avg_pool2d(torch.as_tensor(bi[i_]).view(-1, 1, 64, 64), 6, 4, 1).flatten(1).numpy()
        f_ = f_ - f_.mean(0)
        G_ = f_.T @ f_ / len(i_)
        maps = np.linalg.solve(G_ + .3 * np.trace(G_) / len(G_) * np.eye(len(G_)), f_.T @ R_ / len(i_)).T                 # [neurons x 2, 256]
        maps = maps / np.abs(maps).max(1, keepdims=True)
        side = int(maps.shape[1]**.5)
        assert side == 16
        act, maps = torch.as_tensor(act, device=DEV), torch.as_tensor(maps.astype('f4').reshape(-1, 16, 16), device=DEV)
        print(f'{m} receptive fields of {len(maps)} inputs, share of a map above half of its peak {float((maps.abs() > .5).float().mean()):.3f} | {time.time() - t0:.0f}s', flush=True)
    tX, tI = torch.as_tensor(X, device=DEV), torch.as_tensor(bi, device=DEV).half()
    lin, y0 = torch.as_tensor(lin, device=DEV), torch.as_tensor(y0, device=DEV)
    pen = torch.as_tensor(np.where(use > 0, 0, -1e6).astype('f4'), device=DEV) - .5 * (tX**2).sum(1)
    print(f'{m} {j}: directions {M}, setup {time.time() - t0:.0f}s', flush=True)

    def sketch(x, own=None):
        ll = x @ tX.T + pen
        if own is not None:
            ll[torch.arange(len(x), device=DEV), own] = -1e6
        o = [(y0 + x @ lin).reshape(-1, 1, 64, 64)]
        for t in (1.5, 6.):
            a = torch.softmax(ll / t, 1)
            v, i = a.topk(400, 1)
            v = v / v.sum(1, keepdim=True)
            o.append(torch.bmm(v[:, None].half(), tI[i]).float().reshape(-1, 1, 64, 64))
        o.append(tI[ll.argmax(1)].float().reshape(-1, 1, 64, 64))
        c = torch.softmax(ll / 1.5, 1).amax(1)
        o.append(c[:, None, None, None].expand(-1, 1, 64, 64))
        return torch.cat(o, 1)

    def fast_ocf(q, y):
        B = len(q)
        a_ = F.pad(q, (PAD,) * 4)
        H = a_.shape[-1]
        with torch.no_grad():
            z = F.pad(y, (PAD + 3,) * 4)
            u, v = unit(a_), unit(z[:, 1:-1, 1:-1])
            k = torch.stack([(u - v[:, 2 - yy:2 - yy + H, 2 - x:2 - x + H]).abs().sum((-2, -1)) for yy, x in SH], -1).argmin(1)
            o = torch.tensor(SH, device=DEV)[k]
            g = torch.arange(H + 2, device=DEV)[None] + 2
            z = z[torch.arange(B, device=DEV)[:, None, None], (g - o[:, :1])[:, :, None], (g - o[:, 1:])[:, None]]
        num = den = 0.
        for s in (1, 2, 4):
            f = fields(a_, s)
            e = filt(f.square().sum(1), 2).clamp_min(1e-12)
            with torch.no_grad():
                h = fields(z, s)
                b = filt(h.square().sum(1), 2).clamp_min(0)
            c = torch.stack([(f * h[..., yy:yy + H, x:x + H]).sum(1) for yy in range(3) for x in range(3)], 1)
            dd = torch.stack([b[..., yy:yy + H, x:x + H] for yy in range(3) for x in range(3)], 1)
            c = filt(c, 2).clamp_min(0)
            ag = (c.square() / (e[:, None] * dd).clamp_min(1e-12)).amax(1).clamp_max(1)
            bb = b[:, 1:-1, 1:-1]
            sh = torch.minimum(e, bb) * ag
            num, den = num + sh.sum((-2, -1)), den + (e + bb - sh).sum((-2, -1))
        return 100 * num / den.clamp_min(1e-12)

    blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())

    class Net(nn.Module):
        def __init__(self, c=(32, 64, 128, 192)):
            super().__init__()
            self.d = nn.ModuleList([blk(5, c[0]), blk(c[0], c[1]), blk(c[1] + 64 * rf, c[2]), blk(c[2], c[3])])
            if rf:
                self.f = nn.Sequential(nn.Conv2d(len(maps), 64, 1), nn.GroupNorm(8, 64), nn.GELU())
            self.r = nn.Sequential(nn.Linear(M, 1024), nn.GELU(), nn.Dropout(.1), nn.Linear(1024, 96 * 64))
            self.m = blk(c[3] + 96, c[3])
            self.u = nn.ModuleList([blk(c[3] + c[2], c[2]), blk(c[2] + c[1], c[1]), blk(c[1] + c[0], c[0])])
            self.o = nn.Conv2d(c[0], 1, 1)
            nn.init.zeros_(self.o.weight)

        def forward(self, k, x):
            h, s = k, []
            for i, f in enumerate(self.d):
                h = h if i == 0 else F.max_pool2d(h, 2)
                if rf and i == 2:
                    h = torch.cat([h, self.f((x @ act)[:, :, None, None] * maps)], 1)
                h = f(h)
                s.append(h)
            h = self.m(torch.cat([h, self.r(x / 3).reshape(len(x), 96, 8, 8)], 1))
            for f, q in zip(self.u, s[-2::-1]):
                h = f(torch.cat([F.interpolate(h, scale_factor=2, mode='nearest'), q], 1))
            base = (.5 * k[:, 0] + .5 * k[:, 1]).clamp(.02, .98)
            return self.o(h)[:, 0] + torch.logit(base)
    boot, real = float(arg.get('boot', 0)), float(arg.get('real', 0))
    if real:
        ids = np.setdiff1d(np.arange(2748), d['held'])
        K5 = d['K']
        tK, tY = torch.as_tensor(ids, device=DEV), torch.as_tensor(np.stack([white(d['one'][ids, a]) for a in range(K5)], 1), device=DEV)
    tR = torch.as_tensor((d['res'] @ L).astype('f4'), device=DEV)
    net = Net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=steps, pct_start=.1)
    order = rng.choice(N, steps * bs, p=pr)
    ema, tot = None, []
    load = int(arg.get('load', 0))
    if load:
        net.load_state_dict({k: v.to(DEV) for k, v in torch.load(T / f'd_{m}_{j}{tag}.pt', map_location='cpu').items()})
    for i in range(0 if load else steps):
        k = torch.as_tensor(order[i * bs:(i + 1) * bs], device=DEV)
        x = tX[k] + torch.randn(bs, M, device=DEV) * (.8 + .4 * torch.rand(bs, 1, device=DEV))
        if boot:
            n = int(boot * bs)
            q = torch.randint(0, len(tR), (n,), device=DEV)
            # measured errors contain the noise of 5 repeats; so these examples are a little noisier than 20 repeats
            x[:n] = tX[k[:n]] + tR[q] * (2. * torch.randint(0, 2, (n, 1), device=DEV) - 1)
        if real:
            n = int(real * bs)
            q = torch.randint(0, len(ids), (n,), device=DEV)
            k = k.clone()
            k[:n] = tK[q]
            c = torch.rand(n, K5, device=DEV).argsort(1)[:, :min(rep, K5)]                 # which repeats
            x[:n] = tY[q[:, None], c].mean(1) + .15 * torch.randn(n, M, device=DEV)
        y = tI[k].float().reshape(-1, 64, 64)
        with torch.no_grad():
            s = sketch(x, k)
        z = net(s, x)
        a = min(1., i / steps / .1)
        l1, l2 = F.binary_cross_entropy_with_logits(z, y), 1 - fast_ocf(torch.sigmoid(z), y).mean() / 100
        loss = (1 - (1 - bce) * a) * l1 + a * l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sch.step()
        if i % 20 == 0:
            tot.append((float(l1.detach()), float(l2.detach())))
        if i >= .6 * steps:
            with torch.no_grad():
                v = [q.detach() for q in net.parameters()]
                ema = [q.clone() for q in v] if ema is None else [e.mul_(.99).add_(q, alpha=.01) for e, q in zip(ema, v)]
        if i % (steps // 8) == steps // 8 - 1 or i == 40:
            u = np.mean(tot[-steps // 160 - 1:], 0)
            print(f'{m} {j}{tag} step {i + 1}: cross-entropy {u[0]:.4f}, simple OCF {100 * (1 - u[1]):.2f} | {time.time() - t0:.0f}s', flush=True)
    with torch.no_grad():
        for v, e in zip(net.parameters(), ema or []):
            v.copy_(e)
    net.eval()

    def draw(x, own=None):
        o, k = [], []
        with torch.no_grad():
            for i in range(0, len(x), 48):
                a = torch.as_tensor(x[i:i + 48], device=DEV)
                s = sketch(a, None if own is None else torch.as_tensor(own[i:i + 48], device=DEV))
                o.append(torch.sigmoid(net(s, a)).cpu().numpy())
                k.append(s[:, 3].cpu().numpy())
        return np.concatenate(o), np.concatenate(k)
    te, tb = draw(white(d['Q']))
    he, hb = draw(white(d['Y'][d['held']]))
    v = np.concatenate([rng.choice(np.flatnonzero((kind == q) & (use > 0)), 80) for q in range(1, 4)])
    si, sb = draw(X[v] + rng.normal(size=(len(v), M)).astype('f4'), v)
    np.savez_compressed(T / f'd_{m}_{j}{tag}.npz', te=te, te_best=tb, held=he, held_ids=d['held'])
    torch.save({k: q.cpu() for k, q in net.state_dict().items()}, T / f'd_{m}_{j}{tag}.pt')
    sets = [(f'simulated, {n}', si[80 * i:80 * i + 80], sb[80 * i:80 * i + 80], img[v[80 * i:80 * i + 80]]) for i, n in enumerate(('font characters', 'recombined', 'random strokes'))]
    sets.append((f"known characters kept out, {d['K']} real repeats", he, hb, img[d['held']]))
    if j < 6:
        t1 = np.load(R / 'runs/exp257_t1_clean/t1_order.npz')
        truth = t1['images'][t1['top'][(0 if m == 'mice1' else 4) + j - 1]]
        sets.append(('REHEARSAL: unseen characters, 20 real repeats' + (', drift removed' if fix else ''), te[::2], tb[::2], truth[::2]))
    jobs = [((np.round(a * 255) / 255).astype('f4'), (b >= 128).astype('f4')) for _, x, y, b in sets for a in (x, y)]
    if DEV == 'cuda':
        import ocfdiff
        o = [ocfdiff.fast(*a) for a in jobs]
    else:
        with mp.get_context('spawn').Pool(int(arg.get('pool', 4))) as q:
            o = q.map(official, jobs, chunksize=1)
    for i, s in enumerate(sets):
        a, b = o[2 * i], o[2 * i + 1]
        print(f'{m} {j}{tag} {s[0]}: OCF {a.mean():.2f} +- {a.std() / len(a)**.5:.2f} (best practice image {b.mean():.2f}) | {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
