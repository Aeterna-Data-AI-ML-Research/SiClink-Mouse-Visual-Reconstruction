"""EXP252: fuse any number of Task 3 decoders on the matched held-out queries. Run from the main checkout.

fuse_k.py OUTNAME VARIANT=expert+expert+... [...]      experts: ours, exp70, or a saved ll_{mouse}_<name>.npy; name averages with commas
e.g.  fuse_k.py a ours=ours nc=ours+anscombe_sd0 all=ours+anscombe_sd0,anscombe_sd1+cross_sd0
img:NAME is what remains of expert NAME when only its chosen image is known, as with the published v10 images: the
similarity of that image to every glyph at three blur scales, plus an exact-match flag.
Weights for a session are fit by likelihood on the mouse's other sessions; repeat 3 of the scored session is never used to fit them.
"""
import sys
from pathlib import Path
import numpy as np, torch
from siclink.exp121_core.common import fold_ctx, util_t3
R = Path(__file__).resolve().parents[2] / 'runs/exp252_neuroclip_t3'; N = 2408
torch.set_num_threads(4)
MICE = tuple(a[2:] for a in sys.argv if a.startswith('--mice')) or ('mice1', 'mice2')
SPEC = dict(a.split('=') for a in sys.argv[2:] if '=' in a)
EXACT = '--exact' in sys.argv


def lsm(x):
    return x - torch.logsumexp(x, 1, keepdim=True)


def fit(Ls):
    """Ls: per session, a stack [expert, query, glyph] of log-probabilities. Convex conditional-logit fit by damped Newton."""
    K = len(Ls[0]); w = torch.full((K,), 1. / K, dtype=torch.float64)
    val = lambda w: sum(float((torch.logsumexp(torch.einsum('k,kqg->qg', w.float(), L), 1) - torch.einsum('k,kqq->q', w.float(), L)).mean()) for L in Ls)
    cur = val(w)
    for _ in range(15):
        g = torch.zeros(K, dtype=torch.float64); H = torch.eye(K, dtype=torch.float64) * 1e-5
        for L in Ls:
            p = torch.softmax(torch.einsum('k,kqg->qg', w.float(), L), 1); m = torch.einsum('qg,kqg->kq', p, L)
            g += (m - torch.einsum('kqq->kq', L)).mean(1).double()
            for a in range(K):
                pa = p * L[a]
                for b in range(a, K):
                    h = float(((pa * L[b]).sum(1) - m[a] * m[b]).mean()); H[a, b] += h; H[b, a] += h * (a != b)
        d = torch.linalg.solve(H, g); t = 1.
        while t > 1e-3 and val(w - t * d) > cur: t /= 2
        new = val(w - t * d)
        if cur - new < 1e-6: break
        w, cur = w - t * d, new
    return w


def sink(L, n=40):
    v = torch.zeros(L.shape[1])
    for _ in range(n):
        u = -torch.logsumexp(L + v, 1); v = -torch.logsumexp(L + u[:, None], 0)
    return torch.softmax(L + v, 1)


cache = {}


def simbank():
    if 'sim' not in cache:
        from scipy.ndimage import gaussian_filter
        x = (np.load('data/official_dataset/train/pictures.npz')['images'] >= 128).astype('f4'); out = []
        for sg in (1, 2, 4):
            y = np.stack([gaussian_filter(np.pad(a, 6), sg)[4:-4, 4:-4] for a in x]).reshape(len(x), -1); y -= y.mean(1, keepdims=True); y /= np.linalg.norm(y, axis=1, keepdims=True); out.append(y)
        cache['sim'] = out
    return cache['sim']


def image_evidence(pred, ids):
    """pred: global glyph index per query -> [4, query, glyph] evidence channels"""
    out = [torch.as_tensor(8 * y[pred] @ y[ids].T) for y in simbank()]
    return torch.stack(out + [torch.as_tensor((pred[:, None] == ids[None]).astype('f4'))])


def expert(name, f, m, j, s, ids):
    if name in ('ours', 'exp70'):
        return torch.log(torch.as_tensor(np.load(f".cache_tmp/exp216_220/outer_{'ref' if name == 'ours' else 'ship'}_f{f}_{m}_s{j}.npy")).clamp_min(1e-12))
    if (name, m) not in cache:
        cache[name, m] = np.mean([np.load(R / f'll_{m}_{n}.npy') for n in name.split(',')], 0)
    return lsm(torch.as_tensor(cache[name, m][s][np.ix_(ids, ids)]))


if __name__ == '__main__':
    out, res, wts = {}, {k: [] for k in SPEC}, {k: {m: [] for m in MICE} for k in SPEC}
    names = sorted({e for v in SPEC.values() for e in v.split('+')})
    O = np.load(R / 'ocf_exact.npy') if EXACT else None
    for m in MICE:
        for f in (0, 1):
            c = fold_ctx(f); ids = np.asarray(c['ids']); ss = [int(x[-1]) - 1 for x in c['train_sessions']]
            u = torch.as_tensor(O[np.ix_(ids, ids)] if EXACT else util_t3(f))
            L = {}
            for n in names:
                b = n[4:] if n.startswith('img:') else n; E = [expert(b, f, m, j, ss[j], ids) for j in range(3)]
                if n.startswith('img:'):
                    w = [float(fit([E[i][None] for i in range(3) if i != j])) for j in range(3)]
                    E = [image_evidence(ids[(sink(w[j] * E[j]) @ u.T).argmax(1).numpy()], ids) for j in range(3)]
                L[n] = [e if e.ndim == 3 else e[None] for e in E]
            for k, v in SPEC.items():
                S = [torch.cat([L[n][j] for n in v.split('+')]) for j in range(3)]
                for j in range(3):
                    w = fit([S[i] for i in range(3) if i != j]); q = torch.einsum('k,kqg->qg', w.float(), S[j]); p = sink(q)
                    act = (p @ u.T).argmax(1).numpy(); out[f'{f}_{m}_{j}_{k}'] = ids[act].astype('i2')
                    res[k].append((float(-torch.log(p.diagonal().clamp_min(1e-12)).mean()), float((p.argmax(1) == torch.arange(N)).float().mean()), float(u[act, torch.arange(N)].mean())))
                    wts[k][m].append(w.numpy())
        cache.clear()
    print('variant        bits   top1%   table OCF   by mouse          weights')
    for k in SPEC:
        v = np.array(res[k]).reshape(len(MICE), 6, 3)
        print(f'{k:12s} {np.log2(N) - v[..., 0].mean() / np.log(2):.3f}  {100 * v[..., 1].mean():.2f}   {v[..., 2].mean():.3f}   {v[..., 2].mean(1).round(3).tolist()}  ',
              {m: np.mean(wts[k][m], 0).round(2).tolist() for m in MICE}, flush=True)
    np.savez(R / f'actions_{sys.argv[1]}.npz', **out)
