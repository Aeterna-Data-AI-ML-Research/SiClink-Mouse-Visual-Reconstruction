"""EXP262: the response model as a function of any new image, for the search around the best practice images (chain.py).
fit (rented machine, training recordings only): respond.py out core_tag,core_tag,... [part=0]      writes /tmp/siclink260/resp_{out}.pt: everything predict.py computes besides the networks themselves (regression on the features)
use: r = Responder('u', mouse, d, dev); r(images u1 [n, 64, 64]) -> predicted responses in the coordinates of d['P'] [n, 300] (d = dec.data(...))"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as Fn
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_blocks as B
import v10_encoder as E
import arch
T, HEAD = Path('/tmp/siclink260'), dict(mice1='m16', mice2='m26')


def network(t, dev):
    """one vision model of predict.py -> images [n, 64, 64] in 0..1: (features a, b, c before the projection, prediction for session 6 per mouse)"""
    fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(dev)
    wt = torch.load(T / f'core_{t}.pt', map_location='cpu')
    fc, cc, rk = wt['readouts.m16.fine_w'].shape[1], wt['readouts.m16.feat_w'].shape[1], wt['readouts.m16.feat_w'].shape[2]
    if 'core.stage1.0.weight' in wt and wt['core.stage1.0.weight'].shape[1] == fe.out_ch + 2:
        fe = arch.Dist(fe).to(dev)
    q = E.V6CrossMouseModel({'mice1': (134, 12, 4), 'mice2': (78, 12, 4), 'm16': (125, 12, 1), 'm26': (68, 12, 1)}, in_ch=fe.out_ch, use_sp_resid=True, fine_ch=fc, core_ch=cc, temp_rank=rk).to(dev)
    if arch.kind(wt):
        fe, q.core = arch.Mean().to(dev), arch.build(arch.kind(wt), fc, cc).to(dev)
    q.load_state_dict({k: v.to(dev) for k, v in wt.items()})
    q.eval()

    def run(x, mice=('mice1', 'mice2')):
        f32, f16 = q.core(fe(x[:, None]))
        a = torch.cat([sum(q.readouts[m].forward_single(f32, f16, sess_idx=s) for s in range(4)).flatten(1) / 4 for m in ('mice1', 'mice2')], 1)
        return (a, Fn.avg_pool2d(f16.reshape(len(f16), cc, 16, 16), 2).flatten(1), Fn.avg_pool2d(f32, 2).flatten(1)), {m: q.readouts[HEAD[m]].forward_single(f32, f16, sess_idx=0).flatten(1) for m in mice}
    return run, cc, fc


class Responder:
    def __init__(s, name, m, d, dev):
        s.m, s.dev, s.nets = m, dev, []
        lin, off = torch.as_tensor(d['lin'], device=dev), torch.as_tensor(d['off'], device=dev)
        for t, z in torch.load(T / f'resp_{name}.pt', map_location='cpu', weights_only=False).items():
            run, _, _ = network(t, dev)
            # everything linear is folded into one matrix per feature block
            w = z['w'][m].to(dev) @ lin
            n = [z['mu'][k].shape[0] for k in range(3)]
            wa, wb, wc = w.split(n)
            wa = wa / (z['sd'][0].to(dev)[:, None] * float(z['nm'][0]))
            c = z['c'][m].to(dev) @ lin - z['mu'][0].to(dev) @ wa - (z['mu'][1].to(dev) @ wb) / float(z['nm'][1]) - (z['mu'][2].to(dev) @ wc) / float(z['nm'][2])
            s.nets.append((run, wa, z['P1'].to(dev) @ wb / float(z['nm'][1]), z['P2'].to(dev) @ wc / float(z['nm'][2]), c))
        s.lin, s.off = lin, off

    @torch.no_grad()
    def __call__(s, x, bs=512, amp=True):
        out = []
        for i in range(0, len(x), bs):
            v, p = x[i:i + bs].to(s.dev).float() / 255, 0
            for run, wa, wb, wc, c in s.nets:
                with torch.autocast(s.dev, dtype=torch.float16, enabled=amp and s.dev == 'cuda'):
                    (a, b, f), o = run(v, (s.m,))
                p = p + .5 * o[s.m].float() @ s.lin + .5 * (c + a.float() @ wa + b.float() @ wb + f.float() @ wc)
            out.append(p / len(s.nets) + s.off)
        return torch.cat(out)


if __name__ == '__main__':
    out, tags, part, dev, t0, N = sys.argv[1], sys.argv[2].split(','), int(dict(a.split('=') for a in sys.argv[3:]).get('part', 0)), 'cuda', time.time(), 2748
    img = np.load(T / 'pool.npz')['images'][:N]
    te = np.array_split(np.random.default_rng(9).permutation(N), 8)[part] if part > 0 else np.random.default_rng(9).permutation(N)[:N // 8]
    tr = np.setdiff1d(np.arange(N), te) if part >= 0 else np.arange(N)
    g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
    D = {}
    for m in HEAD:
        Y = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
        K = Y.shape[1]
        W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, Y.shape[2]) * np.sqrt(K / (K - 1)), alpha=.45)
        Z = g(Y @ W)
        C = Z[tr] - Z[tr].mean((0, 1))
        S = (C.sum(1).T @ C.sum(1) - torch.einsum('nki,nkj->ij', C, C)) / (len(tr) * K * (K - 1))
        V = torch.linalg.eigh((S + S.T) / 2)[1].flip(1)
        D[m] = dict(A=Z.mean(1) @ V, back=V.T @ torch.linalg.inv(g(W)))
    LAM = torch.as_tensor(np.geomspace(.05, 1000, 20), device=dev)
    fold, trt, keep = np.random.default_rng(5).permutation(len(tr)) % 6, torch.as_tensor(tr, device=dev), {}
    for t in tags:
        run, cc, fc = network(t, dev)
        torch.manual_seed(0)
        P1, P2 = torch.randn(cc * 64, 1500, device=dev) / 1500**.5, torch.randn(fc * 256, 1500, device=dev) / 1500**.5
        with torch.no_grad():
            r = []
            for i in range(0, N, 229):
                (a, b, c), _ = run(torch.as_tensor(img[i:i + 229].astype('f4') / 255, device=dev))
                r.append((a, b @ P1, c @ P2))
            F0 = [torch.cat([x[k] for x in r]) for k in range(3)]
            mu = [f.mean(0) for f in F0]
            sd = [(F0[0] - mu[0]).std(0).clamp_min(1e-3), 1., 1.]
            F0 = [(f - a) / b for f, a, b in zip(F0, mu, sd)]
            nm = [(f**2).sum(1).mean().sqrt() * 3**.5 for f in F0]
            F0 = torch.cat([f / n for f, n in zip(F0, nm)], 1).double()
            G = F0 @ F0.T
            z = dict(P1=P1.cpu(), P2=P2.cpu(), mu=[x.cpu() for x in mu], sd=[sd[0].cpu(), 1., 1.], nm=[float(x) for x in nm], w={}, c={})
            for m, d in D.items():
                err = 0
                for f in range(6):
                    a, b = trt[torch.as_tensor(fold != f, device=dev)], trt[torch.as_tensor(fold == f, device=dev)]
                    l, Q = torch.linalg.eigh(G[a][:, a])
                    c = d['A'][a].mean(0)
                    x, y = G[b][:, a] @ Q, Q.T @ (d['A'][a] - c)
                    err = err + torch.stack([((c + (x / (l + v)) @ y - d['A'][b])**2).sum(0) for v in LAM])
                pick = LAM[err.argmin(0)]
                l, Q = torch.linalg.eigh(G[trt][:, trt])
                c = d['A'][trt].mean(0)
                w = F0[trt].T @ (Q @ ((Q.T @ (d['A'][trt] - c)) / (l[:, None] + pick[None])))
                z['w'][m], z['c'][m] = (w @ d['back']).float().cpu(), (c @ d['back']).float().cpu()
            keep[t] = z
        print(f'{t} | {time.time() - t0:.0f}s', flush=True)
    torch.save(keep, T / f'resp_{out}.pt')
