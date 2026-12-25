"""EXP252: Task 3 decoder fusion on the full four-session, 2748-glyph setting (repeats 0-2 decode repeat 3).

This matches both the real test (one trial per glyph, four sessions, two mice) and the v10 author's validation.
  python fuse4.py OUTNAME VARIANT=expert+expert ...      experts: e70, cnn5, cnn10, or saved ll_{mouse}_<name>.npy (commas average)
  img:A&B = only the image chosen by the fusion of A and B is known (4 similarity channels), as for the published v10 images
  pics:NAME = only the output images of a stand-in decoder are known: glyph picks when it is confident, generated images otherwise
Weights for a session are fit by likelihood on the mouse's other three sessions.
"""
import sys
from pathlib import Path
import numpy as np, torch
from nc import N, OUT, REPO, pictures
PUB = REPO.parent / 'Untitled/runs/exp241_245/public'
torch.set_num_threads(4)
M = ('mice1', 'mice2')


def lsm(x):
    return x - torch.logsumexp(x, 1, keepdim=True)


def fit(Ls, ridge=1e-5):
    """Ls: per session [expert, query, glyph] scores with truth on the diagonal; damped Newton for the conditional logit."""
    K = len(Ls[0]); w = torch.full((K,), 1. / K, dtype=torch.float64)

    def val(w):
        s = 0.
        for L in Ls:
            q = torch.tensordot(w.float(), L, 1); s += float((torch.logsumexp(q, 1) - q.diagonal()).mean())
        return s
    cur = val(w)
    for _ in range(15):
        g = torch.zeros(K, dtype=torch.float64); H = torch.eye(K, dtype=torch.float64) * ridge
        for L in Ls:
            p = torch.softmax(torch.tensordot(w.float(), L, 1), 1); m = torch.stack([(p * l).sum(1) for l in L])
            g += torch.stack([(m[k] - L[k].diagonal()).mean() for k in range(K)]).double()
            for a in range(K):
                pa = p * L[a]
                for b in range(a, K):
                    h = float(((pa * L[b]).sum(1) - m[a] * m[b]).mean()); H[a, b] += h; H[b, a] += h * (a != b)
        d = torch.linalg.solve(H, g); t = 1.
        while t > 1e-3 and val(w - t * d) > cur: t /= 2
        w = w - t * d; new = val(w)
        if cur - new < 1e-6: break
        cur = new
    return w


def sink(L, n=40):
    v = torch.zeros(L.shape[1])
    for _ in range(n):
        u = -torch.logsumexp(L + v, 1); v = -torch.logsumexp(L + u[:, None], 0)
    return torch.softmax(L + v, 1)


def util():
    import os
    if os.environ.get('UTIL'): return torch.as_tensor(np.load(OUT / f"{os.environ['UTIL']}.npy").astype('f4'))      # e.g. UTIL=table2, see table2.py
    p = OUT / 'util_full.npy'
    if not p.exists():
        import os
        os.chdir(REPO.parent / 'Untitled'); sys.path.insert(0, '.')
        from scripts.exp40_portable import corrected_utility
        np.save(p, corrected_utility(np.load('runs/exp40_expected_utility/utility_ffull.npy'), dict(np.load('runs/exp43_matrix_completion/correction_ffull.npz'))).astype('f4'))
    return torch.as_tensor(np.load(p))


def simbank(_={}):
    if not _:
        _['b'] = [blur_unit((pictures()[0] >= 128).astype('f4'), s) for s in (1, 2, 4)]
    return _['b']


def blur_unit(x, s):
    from scipy.ndimage import gaussian_filter
    y = gaussian_filter(np.pad(x, ((0, 0), (4, 4), (4, 4))), (0, s, s)).reshape(len(x), -1); y -= y.mean(1, keepdims=True)
    return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-6)


def image_evidence(images, other=None):
    """images [query, 64, 64] in 0..1 -> [4, query, glyph]: blurred correlations at three scales and a sharp near-match term.
    other [query] marks images that are not a training glyph: they get their own three weights (7 channels in total)"""
    if other is not None:
        c = image_evidence(images); o = torch.as_tensor(np.asarray(other)).float()[None, :, None]; return torch.cat([c * (1 - o), c[:3] * o])
    c = [torch.as_tensor(8 * blur_unit(images, s) @ y.T) for s, y in zip((1, 2, 4), simbank())]
    return torch.stack(c + [(c[0] / 8 > .97).float()])


def pics(name, m, j):
    with np.load(OUT / f'pics_{name}_{m}_{j}.npz') as z: return image_evidence(z['images'].astype('f4') / 255, z['other'])


def expert(name, m, split='inner', full=''):
    """list of four [query, glyph] score matrices; split 'inner' = held-out repeat 3, 'test' = real Task 3 trials"""
    if name == 'e70':
        return [torch.log(torch.as_tensor(np.load(PUB / f'{split}_{m}_{j}.npz')['posterior']).clamp_min(1e-12)) for j in range(4)]
    if name.startswith('cnn'):
        return [lsm(torch.as_tensor(np.load(PUB / f'lik_{split}_{m}_{name[3:]}_{j}.npy'))) for j in range(4)]
    x = [np.load(OUT / f'll_{m}_{n}.npy', mmap_mode='r') for n in name.split(',')]
    return [lsm(torch.as_tensor(np.mean([a[j] for a in x], 0))) for j in range(4)]


if __name__ == '__main__':
    SPEC = dict(a.split('=') for a in sys.argv[2:] if '=' in a); names = sorted({e for v in SPEC.values() for e in v.split('+')}); MS = tuple(a[2:] for a in sys.argv if a.startswith('--mice')) or M
    u = util(); pix = (pictures()[0] >= 128).astype('f4'); out, res, wts = {}, {k: [] for k in SPEC}, {k: {} for k in SPEC}; ar = torch.arange(N)
    for m in MS:
        L = {}
        for n in names:
            if n.startswith('img:'):                       # img:a&b = the glyph picked by the fitted fusion of a and b, nothing else
                Q = [torch.stack(x) for x in zip(*[expert(k, m) for k in n[4:].split('&')])]
                E = [image_evidence(pix[(sink(torch.tensordot(fit([Q[i] for i in range(4) if i != j]).float(), Q[j], 1)) @ u.T).argmax(1).numpy()]) for j in range(4)]
            elif n.startswith('pics:'): E = [pics(n[5:], m, j) for j in range(4)]      # stand-in output images from mkproxy.py
            else: E = expert(n, m)
            L[n] = [e if e.ndim == 3 else e[None] for e in E]
        for k, v in SPEC.items():
            S = [torch.cat([L[n][j] for n in v.split('+')]) for j in range(4)]; W = []
            for j in range(4):
                w = fit([S[i] for i in range(4) if i != j]); q = torch.tensordot(w.float(), S[j], 1); p = sink(q); act = (p @ u.T).argmax(1)
                out[f'all_{m}_{j}_{k}'] = act.numpy().astype('i2'); W.append(w.numpy())
                res[k].append((float(-torch.log(p.diagonal().clamp_min(1e-12)).mean()), float((p.argmax(1) == ar).float().mean()), float(u[act, ar].mean())))
                if '--save' in sys.argv: np.save(OUT / f'post_{sys.argv[1]}_{k}_{m}_{j}.npy', p.numpy().astype('f2'))
            wts[k][m] = np.mean(W, 0).round(2).tolist()
    print('variant          bits   top1%   table OCF   by mouse          weights')
    for k in SPEC:
        v = np.array(res[k]).reshape(len(MS), 4, 3)
        print(f'{k:14s} {np.log2(N) - v[..., 0].mean() / np.log(2):.3f}  {100 * v[..., 1].mean():.2f}   {v[..., 2].mean():.3f}   {v[..., 2].mean(1).round(3).tolist()}  ', wts[k], flush=True)
    np.savez(OUT / f'actions_{sys.argv[1]}.npz', **out)
