"""predict_mac.py with a store: the regression of a network is computed once (/tmp/siclink262/diag/reg_NAME_PART.pt), later runs only predict (seconds for some thousand pictures).
predict.py for the Mac: networks on MPS, regressions on the processor. EXP260: responses to all images of a pool, averaged over several vision models; per model half its own prediction and half a regression on its features (as rg.py).
usage: predict.py pool_name out_tag core_tag,core_tag,... [part]      part 1-7: another eighth left out, only the training characters are predicted; -1: models trained on all characters (final)"""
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
T, t0, dev = Path('/tmp/siclink260'), time.time(), 'cpu'
net = 'cuda' if torch.cuda.is_available() else 'mps'                    # Dec 29: the same script on a rented machine (EXP271, cloud/job141.sh)
name, out, tags = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
img = np.load(T / f'{name}.npz')['images']
N, G6 = 2748, (('m16', 'mice1'), ('m26', 'mice2'))
part = int(sys.argv[4]) if len(sys.argv) > 4 else 0
te = np.array_split(np.random.default_rng(9).permutation(N), 8)[part] if part > 0 else np.random.default_rng(9).permutation(N)[:N // 8]
if part > 0 and 'whole' not in sys.argv:                               # whole: all images of the pool, for a test on another eighth (EXP262)
    img = img[:N]
tr = np.setdiff1d(np.arange(N), te) if part >= 0 else np.arange(N)
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
D = {}
for _, m in G6:
    Y = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
    K = Y.shape[1]
    W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, Y.shape[2]) * np.sqrt(K / (K - 1)), alpha=.45)
    Z = g(Y @ W)
    A, C = Z.mean(1), Z[tr] - Z[tr].mean((0, 1))
    S = (C.sum(1).T @ C.sum(1) - torch.einsum('nki,nkj->ij', C, C)) / (len(tr) * K * (K - 1))
    V = torch.linalg.eigh((S + S.T) / 2)[1].flip(1)
    D[m] = dict(W=W, V=V, A=A @ V, noise=((Z[te] - A[te][:, None])**2).sum() / (K - 1) / K, back=V.T @ torch.linalg.inv(g(W)), sum=np.zeros((len(img), Y.shape[2]), 'f4'))
LAM = torch.as_tensor(np.geomspace(.05, 1000, 20), device=dev)
fold, trt = np.random.default_rng(5).permutation(len(tr)) % 6, torch.as_tensor(tr, device=dev)
share = lambda d, p: float(1 - (((d['A'][te] - p)**2).sum() - d['noise']) / (((d['A'][te] - d['A'][tr].mean(0))**2).sum() - d['noise']))
for t in tags:
    fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(net)
    wt = torch.load(Path('/tmp/siclink262/up_e') / f'core_{t}.pt', map_location='cpu')
    fc, cc, rk = wt['readouts.m16.fine_w'].shape[1], wt['readouts.m16.feat_w'].shape[1], wt['readouts.m16.feat_w'].shape[2]       # sizes from the file
    if 'core.stage1.0.weight' in wt and wt['core.stage1.0.weight'].shape[1] == fe.out_ch + 2:
        fe = arch.Dist(fe).to(net)
    q = E.V6CrossMouseModel({'mice1': (134, 12, 4), 'mice2': (78, 12, 4), 'm16': (125, 12, 1), 'm26': (68, 12, 1)}, in_ch=fe.out_ch, use_sp_resid=True, fine_ch=fc, core_ch=cc, temp_rank=rk).to(net)
    if arch.kind(wt):
        fe, q.core = arch.Mean().to(net), arch.build(arch.kind(wt), fc, cc).to(net)
    q.load_state_dict({k: v.to(net) for k, v in wt.items()})
    q.eval()
    torch.manual_seed(0)
    P1, P2 = (torch.randn(cc * 64, 1500) / 1500**.5).to(net), (torch.randn(fc * 256, 1500) / 1500**.5).to(net)

    def feats(x):
        f32, f16 = q.core(fe(torch.as_tensor(x.astype('f4') / 255, device=net)[:, None]))
        a = torch.cat([sum(q.readouts[m].forward_single(f32, f16, sess_idx=s) for s in range(4)).flatten(1) / 4 for m in ('mice1', 'mice2')], 1)
        b = Fn.avg_pool2d(f16.reshape(len(f16), cc, 16, 16), 2).flatten(1) @ P1
        c = Fn.avg_pool2d(f32, 2).flatten(1) @ P2
        return (a.cpu(), b.cpu(), c.cpu()), {m: q.readouts[h].forward_single(f32, f16, sess_idx=0).flatten(1).cpu() for h, m in G6}
    with torch.no_grad():
        store = Path('/tmp/siclink262/diag') / f'reg_{t}_{part}.pt'
        if store.exists():
            mu, sd, nm, wc = torch.load(store, map_location='cpu', weights_only=False)
            for m, d in D.items(): d['w'], d['c'] = wc[m]
        else:
            r = [feats(img[i:i + 229])[0] for i in range(0, N, 229)]
            F0 = [torch.cat([x[k] for x in r]) for k in range(3)]
            mu = [f.mean(0) for f in F0]
            sd = [(F0[0] - mu[0]).std(0).clamp_min(1e-3), 1., 1.]
            F0 = [(f - a) / b for f, a, b in zip(F0, mu, sd)]
            nm = [(f**2).sum(1).mean().sqrt() * 3**.5 for f in F0]
            F0 = torch.cat([f / n for f, n in zip(F0, nm)], 1).double()
            G = F0 @ F0.T
            for m, d in D.items():
                err = 0
                for f in range(6):
                    a, b = trt[torch.as_tensor(fold != f, device=dev)], trt[torch.as_tensor(fold == f, device=dev)]
                    l, Q = torch.linalg.eigh(G[a][:, a])
                    c = d['A'][a].mean(0)
                    x, y = G[b][:, a] @ Q, Q.T @ (d['A'][a] - c)
                    err = err + torch.stack([((c + (x / (l + z)) @ y - d['A'][b])**2).sum(0) for z in LAM])
                pick = LAM[err.argmin(0)]
                l, Q = torch.linalg.eigh(G[trt][:, trt])
                c = d['A'][trt].mean(0)
                w = F0[trt].T @ (Q @ ((Q.T @ (d['A'][trt] - c)) / (l[:, None] + pick[None])))
                d['w'], d['c'] = (w @ d['back']).float(), (c @ d['back']).float()
            store.parent.mkdir(exist_ok=True); torch.save((mu, sd, nm, {m: (d['w'], d['c']) for m, d in D.items()}), store)
        for i in range(0, len(img), 512):
            f, o = feats(img[i:i + 512])
            f = torch.cat([(x - a) / b / n for x, a, b, n in zip(f, mu, sd, nm)], 1)
            for m, d in D.items():
                d['sum'][i:i + 512] += ((.5 * o[m] + .5 * (d['c'] + f @ d['w'])) / len(tags)).cpu().numpy()
    print(f'{t} | {time.time() - t0:.0f}s', flush=True)
for m, d in D.items():
    p = g(d['sum'][:N] @ d['W']) @ d['V']
    print(f'{m} {out}: share explained on the check characters {share(d, p[te]):.3f}', flush=True)
    np.savez(T / f'e_{m}_6{out}.npz', pred=d['sum'].astype('f2'), held=te if part >= 0 else te[:8], W=d['W'])       # final: only 8 characters stay out of the drawing examples, as a smoke test
