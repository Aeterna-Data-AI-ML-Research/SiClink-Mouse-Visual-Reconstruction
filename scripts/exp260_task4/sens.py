"""EXP260: does a vision network pretrained on other mice help? Core of the 'generalization model' of sinzlab/sensorium (MIT licence, 7 mice, 54,569 neurons of the visual cortex, natural images),
file notebooks/model_tutorial/model_checkpoints/pretrained/generalization_model.pth, sha256 9d12530b...d8221a35. Structure rewritten here from its printed description; nothing of it is trained further.
Regression from its features to the response of session 6, one ridge strength per direction chosen on 6 folds of the training characters, share explained on the 343 check characters.
usage: sens.py [cores=v1,v2,v3,v4]"""
import sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn
sys.argv, arg = [sys.argv[0], 'poolo', '_x', 'none'], dict(a.split('=') for a in sys.argv[1:])
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_blocks as B
import v10_encoder as E
T, dev, t0 = Path('/tmp/siclink260'), 'cuda', time.time()
N = 2748
img = np.load(T / 'pool.npz')['images'][:N].astype('f4')
te = np.random.default_rng(9).permutation(N)[:N // 8]
tr = np.setdiff1d(np.arange(N), te)
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)


class Core(nn.Module):
    def __init__(s):
        super().__init__()
        w = torch.load(T / 'generalization_model.pth', map_location='cpu', weights_only=True)
        s.l = nn.ModuleList()
        for i in range(4):
            if i == 0:
                c = nn.Sequential(nn.Conv2d(1, 64, 9, bias=False))
                c[0].weight.data = w['core.features.layer0.conv.weight']
            else:
                c = nn.Sequential(nn.Conv2d(64, 64, 1, bias=False), nn.Conv2d(64, 64, 7, padding=3, groups=64, bias=False), nn.Conv2d(64, 64, 1, bias=False))
                for q, k in zip(c, ('in_depth_conv', 'spatial_conv', 'out_depth_conv')):
                    q.weight.data = w[f'core.features.layer{i}.ds_conv.{k}.weight']
            b = nn.BatchNorm2d(64)
            b.load_state_dict({k: w[f'core.features.layer{i}.norm.{k}'] for k in b.state_dict()})
            s.l.append(nn.Sequential(c, b, nn.ELU()))

    def forward(s, x):
        o = []
        for q in s.l:
            x = q(x)
            o.append(x)
        return o


core = Core().to(dev).eval()
D = {}
for m in ('mice1', 'mice2'):
    Y = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
    K = Y.shape[1]
    W = E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, Y.shape[2]) * np.sqrt(K / (K - 1)), alpha=.45)
    Z = g(Y @ W)
    A, C = Z.mean(1), Z[tr] - Z[tr].mean((0, 1))
    S = (C.sum(1).T @ C.sum(1) - torch.einsum('nki,nkj->ij', C, C)) / (len(tr) * K * (K - 1))
    V = torch.linalg.eigh((S + S.T) / 2)[1].flip(1)
    D[m] = dict(W=W, V=V, A=A @ V, noise=float(((Z[te] - A[te][:, None])**2).sum() / (K - 1) / K))
LAM = torch.as_tensor(np.geomspace(.05, 1000, 20), device=dev)
fold, trt = np.random.default_rng(5).permutation(len(tr)) % 6, torch.as_tensor(tr, device=dev)
share = lambda d, p: float(1 - (((d['A'][te] - p)**2).sum() - d['noise']) / (((d['A'][te] - d['A'][tr].mean(0))**2).sum() - d['noise']))


def kernel(f):
    f = f.double()
    f = f - f[trt].mean(0)
    return f @ f.T / (f[trt]**2).sum(1).mean()


def ridge(G, d):
    """predictions of all characters (training characters: out of fold), inner share"""
    o, err = [], 0
    for f in range(6):
        a, b = trt[torch.as_tensor(fold != f, device=dev)], trt[torch.as_tensor(fold == f, device=dev)]
        l, Q = torch.linalg.eigh(G[a][:, a])
        c = d['A'][a].mean(0)
        x, y = G[b][:, a] @ Q, Q.T @ (d['A'][a] - c)
        p = torch.stack([c + (x / (l + z)) @ y for z in LAM])
        o.append((b, p))
        err = err + ((p - d['A'][b])**2).sum(1)
    k = err.argmin(0)
    P = torch.zeros_like(d['A'])
    for b, p in o:
        P[b] = p[k, :, torch.arange(len(k), device=dev)].T
    l, Q = torch.linalg.eigh(G[trt][:, trt])
    c = d['A'][trt].mean(0)
    P[te] = c + G[te][:, trt] @ (Q @ ((Q.T @ (d['A'][trt] - c)) / (l[:, None] + LAM[k][None])))
    return P, float(err.amin(0).sum())


K = {}
with torch.no_grad():
    for size in (32, 48, 64, 96):
        for name, mean, sd in (('natural scale', 113., 60.), ('own scale', img.mean(), img.std())):
            x = torch.as_tensor((img - mean) / sd, device=dev)[:, None]
            pad = 8 if size < 64 else 6                                           # the visual field around the picture is black
            x = Fn.interpolate(x, size=(size, size), mode='area' if size < 64 else 'bilinear', **({} if size < 64 else dict(align_corners=False)))
            x = Fn.pad(x, (pad,) * 4, value=float((0 - mean) / sd))
            o = [[], [], [], []]
            for i in range(0, N, 128):
                for q, f in zip(o, core(x[i:i + 128])):
                    q.append(Fn.adaptive_avg_pool2d(f, 12).flatten(1))
            o = [torch.cat(q) for q in o]
            for l_, names in ((o[3:], 'last layer'), (o, 'all layers')):
                K[size, name, names] = sum(kernel(f / f.std()) for f in l_) / len(l_)
res = {}
for k, G in K.items():
    r = {m: ridge(G, d) for m, d in D.items()}
    res[k] = r
    print(k, ' '.join(f"{m} {share(D[m], r[m][0][te]):.3f} (inner error {r[m][1] / 1e3:.2f})" for m in D), f'| {time.time() - t0:.0f}s', flush=True)
best = min(res, key=lambda k: sum(res[k][m][1] / float(((D[m]['A'][trt] - D[m]['A'][trt].mean(0))**2).sum()) for m in D))
print('best by the training characters alone:', best)
# with our own models
tags = arg.get('cores', 'v1,v2,v3,v4').split(',')
own, GA = {m: 0 for m in D}, 0
with torch.no_grad():
    for t in tags:
        fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(dev)
        q = E.V6CrossMouseModel({'mice1': (134, 12, 4), 'mice2': (78, 12, 4), 'm16': (125, 12, 1), 'm26': (68, 12, 1)}, in_ch=fe.out_ch, use_sp_resid=True, fine_ch=64, core_ch=128, temp_rank=6).to(dev)
        q.load_state_dict({k: v.to(dev) for k, v in torch.load(T / f'core_{t}.pt').items()})
        q.eval()
        F0, O = [[], [], []], {m: [] for m in D}
        for i in range(0, N, 229):
            f32, f16 = q.core(fe(torch.as_tensor(img[i:i + 229] / 255, device=dev)[:, None]))
            F0[0].append(torch.cat([sum(q.readouts[m].forward_single(f32, f16, sess_idx=s) for s in range(4)).flatten(1) / 4 for m in ('mice1', 'mice2')], 1))
            F0[1].append(Fn.avg_pool2d(f16.reshape(len(f16), 128, 16, 16), 2).flatten(1))
            F0[2].append(Fn.avg_pool2d(f32, 2).flatten(1))
            for h, m in (('m16', 'mice1'), ('m26', 'mice2')):
                O[m].append(q.readouts[h].forward_single(f32, f16, sess_idx=0).flatten(1))
        F0 = [torch.cat(x) for x in F0]
        F0[0] = F0[0] / F0[0].std(0).clamp_min(1e-3)
        GA = GA + sum(kernel(f) for f in F0) / 3 / len(tags)
        for m in D:
            own[m] = own[m] + g((torch.cat(O[m]).cpu().numpy() @ D[m]['W'])) @ D[m]['V'] / len(tags)
for m, d in D.items():
    a, b = ridge(GA, d)[0], res[best][m][0]
    c = ridge(.7 * GA + .3 * K[best], d)[0]
    print(m, f"own networks {share(d, own[m][te]):.4f}; half regression on own features {share(d, (.5 * own[m] + .5 * a)[te]):.4f}; with the pretrained features in that regression {share(d, (.5 * own[m] + .5 * c)[te]):.4f};",
          'pretrained regression mixed in at 10 / 20 / 30 / 40%:', ' '.join(f"{share(d, ((1 - w) * (.5 * own[m] + .5 * a) + w * b)[te]):.4f}" for w in (.1, .2, .3, .4)), f'| {time.time() - t0:.0f}s', flush=True)
