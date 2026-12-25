"""EXP256: remove what a trial's own character evokes, so that similar characters no longer look like neighbours.

Two steps, both without the trial itself: (1) prediction from the character image, trained on other characters (kernel ridge, 8 folds);
(2) the average of the character's other trials in all sessions, shrunk by its reliability. Task 3 trials (unknown character) stay as they are.
usage: evoked.py fast_tag fit_sessions test_session      re-runs the yardstick of bound.py / slow.py after the removal"""
import sys
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from nce import Rec, OUT, dev
from nce2 import ROOT
from tok import G, C1, SELF, tokens
from slow import counts

K = G + C1


def image_kernel():
    p = OUT / 'image_kernel.npy'
    if not p.exists():
        g = (np.load(ROOT / 'train/pictures.npz')['images'] >= 128).astype('f4')
        t1 = np.load(SELF / 'self_mice1.npz')['gallery'].reshape(C1, 64, 64).astype('f4') / 255
        x = np.concatenate([g, (t1 >= .5).astype('f4')])
        f = []
        for s in (1.5, 3, 5):
            f.append(gaussian_filter(x, (0, s, s))[:, 2::4, 2::4].reshape(K, -1))
        a = gaussian_filter(x, (0, 1, 1))
        gy, gx = np.gradient(a, axis=(1, 2))
        for th in np.arange(4) * np.pi / 4:
            f.append(gaussian_filter((gx * np.cos(th) + gy * np.sin(th))**2, (0, 4, 4))[:, 4::8, 4::8].reshape(K, -1) * 3)
        f = [(y - y.mean(0)) / y.std() / y.shape[1]**.5 for y in f]
        f = np.concatenate(f, 1)
        d = ((f**2).sum(1)[:, None] + (f**2).sum(1) - 2 * f @ f.T).clip(0)
        np.save(p, np.exp(-d / np.median(d)).astype('f4'))
    return torch.as_tensor(np.load(p))


def remove(Y, T, verbose=''):
    """Y: list of [trials, dims] per session (same mouse), T: list of character ids (-1 unknown). Returns the residuals."""
    Kx = image_kernel().double()
    Y = [(y - y.mean(0)) / (y.std(0) + 1e-6) for y in Y]
    t = torch.as_tensor(np.concatenate(T), device=dev)
    y = torch.cat(Y)
    ok = t >= 0
    n = torch.zeros(K, device=dev).index_add_(0, t[ok], torch.ones(int(ok.sum()), device=dev))
    s = torch.zeros(K, y.shape[1], device=dev).index_add_(0, t[ok], y[ok])
    mu = (s / n[:, None]).cpu().double()
    w = n.cpu().double()
    pred = torch.zeros_like(mu)
    fold = torch.as_tensor(np.random.default_rng(0).permutation(K) % 8)
    best = None
    for lam in (3., 10., 30., 100.):  # noise variance of a character mean is about 1 / n
        q = torch.zeros_like(mu)
        for f in range(8):
            a, b = fold != f, fold == f
            q[b] = Kx[b][:, a] @ torch.linalg.solve(Kx[a][:, a] + torch.diag(lam * 16 / w[a]), mu[a])
        r2 = float(((mu**2).sum() - ((mu - q)**2).sum()) / (mu**2).sum())
        if best is None or r2 > best[0]:
            best = (r2, lam)
            pred = q
    pr = pred.float().to(dev)
    tt = t.clamp_min(0)
    e = y - pr[tt]
    s = torch.zeros(K, y.shape[1], device=dev).index_add_(0, t[ok], e[ok])
    m1 = s / n[:, None]
    tr = slice(0, G)  # reliability of what is left, from training characters (16 trials each)
    var_e = (m1[tr].var(0) - e[ok].var(0) / 16).clamp_min(0)
    lo = (s[tt] - e) / (n[tt][:, None] - 1)
    shrink = var_e / (var_e + e[ok].var(0) / (n[tt][:, None] - 1))
    out = torch.where(ok[:, None], e - shrink * lo, y)
    if verbose:
        ev = (torch.as_tensor(mu).float().to(dev)[tr].var(0) - 1 / 16).clamp_min(0)
        print(f'{verbose}: character share of variance {float(ev.mean()):.3f} (largest {float(ev.max()):.2f}); image explains {best[0]:.2f} of character means (lambda {best[1]:.0f}); left for step 2: {float(var_e.mean()):.3f}', flush=True)
    return list(out.split([len(x) for x in Y]))


def mouse_tokens(m):
    R = [Rec(m, j) for j in range(1, 5)]
    return R, [tokens(m, j, r.label, r.kind) for j, r in zip(range(1, 5), R)]


def states(m, ks=12, lam=.05, verbose=True):
    """slow state of every trial of a mouse, character response removed; canonical directions between trial halves, fit on the residuals"""
    R, T = mouse_tokens(m)
    H = [remove([counts(r, *w) for r in R], T, f'{m} {w[0]}-{w[1]} ms' if verbose else '') for w in ((0, 125), (125, 250))]
    out = []
    for X, Y in zip(*H):
        n = len(X)

        def white(Z):
            e, v = torch.linalg.eigh((Z.T @ Z / n).cpu())
            return (v @ torch.diag((e + lam) ** -.5) @ v.T).to(dev)
        Wx, Wy = white(X), white(Y)
        U, s, V = torch.linalg.svd(((X @ Wx).T @ (Y @ Wy) / n).cpu())
        z = X @ Wx @ U[:, :ks].to(dev) + Y @ Wy @ V[:ks].T.to(dev)
        rank = z.argsort(0).argsort(0).float()
        out.append((torch.erfinv((2 * rank + 1) / n - 1) * 2**.5, s[:ks].to(dev)))
    return out


if __name__ == '__main__':
    from bound import parts, pooled
    tag, use, test = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3])
    pi = torch.as_tensor(np.load(OUT / f"gpi_{tag}_{''.join(use)}.npy")).to(dev)
    i, j = torch.where(pi > .03)
    q = pi[i, j]
    perm = torch.randperm(G, device=dev)
    for m in ('mice1', 'mice2'):
        R, T = mouse_tokens(m)
        P = [parts(m, s, tag) for s in range(1, 5)]
        a, b1, b2, o = P[test - 1]
        sd = b2.std(0)
        b2c = remove([p[2] for p in P], T, f'{m} 40-90 ms part')[test - 1] * sd
        z, c = states(m)[test - 1]
        za = z * c / (1 - c**2)
        f = lambda A, B: (lambda E: '%+.3f (shuffled %+.3f, reversed %+.3f)' % tuple(float(torch.log1p(q * (E[x, y] - 1)).sum() / q.sum()) for x, y in ((i, j), (i, perm[j]), (j, i))))(pooled(A, B, o))
        print(m, '0-40 ms only:', f(a, b1), flush=True)
        for be in (.5, 1.):
            print(m, f'+ 40-90 ms at {be}: before', f(a, b1 + be * b2), '| character removed', f(a, b1 + be * b2c), flush=True)
        for al in (.2, .5):
            print(m, f'state, character removed, weight {al}: alone', f(al * za, z), '| with 0-40 and 40-90 at .5', f(torch.cat([a, al * za], 1), torch.cat([b1 + .5 * b2c, z], 1)), flush=True)
