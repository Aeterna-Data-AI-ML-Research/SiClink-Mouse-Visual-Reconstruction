"""EXP265 (Dec 27, 2026): can the part of the repeatable session 6 response that the vision models miss (about half) be predicted from the MEASURED misses of similar training characters?
Honest predictions (oofg: every character predicted by models that never saw it), residual = measured average - prediction; leave-one-out kernel regression of the residual on picture similarity
(blurred pixels whole / in a 3 x 3 grid of regions, or distance of the predicted responses). Bandwidth and number of neighbours are chosen on one half of the characters and judged on the other.
Training recordings only.      usage: restransfer.py mouse [M=300]"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
T, t0 = Path('/tmp/siclink260'), time.time()
m = sys.argv[1]; M = int(dict(a.split('=') for a in sys.argv[2:]).get('M', 300))
f, e, o = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_AB.npz'), np.load(T / f'oofg_{m}.npz')
W, tr, ids = e['W'], f['tr'].astype('f4'), o['ids']
K = tr.shape[1]
print(m, 'trials', tr.shape, 'honest predictions for', len(ids), 'characters', o['pred'].shape, flush=True)
P0 = e['pred'][:2748].astype('f4') @ W; c = P0.mean(0)
ev, V = np.linalg.eigh(np.cov((P0 - c).T)); V = np.ascontiguousarray(V[:, ::-1][:, :M])
Y = ((tr.mean(1) @ W - c) @ V)[ids]; P = (o['pred'].astype('f4') @ W - c) @ V
noise = ((((tr[ids] - tr[ids].mean(1, keepdims=True)) @ W @ V)**2).sum((0, 1)) / (len(ids) * (K - 1))) / K        # noise variance of the 5-trial average, per direction
am, bm = P.mean(0), Y.mean(0); g = ((P - am) * (Y - bm)).mean(0) / ((P - am)**2).mean(0); g = np.clip(g, 0, 1.5)
R = (Y - bm) - g * (P - am)                                                  # what the model misses (plus trial noise)
sig = ((Y - bm)**2).mean(0) - noise; err = (R**2).mean(0) - noise
print(f'repeatable variance {sig.sum():.2f}, model error {err.sum():.2f}, share explained by the model {1 - err.sum() / sig.sum():.3f}; trial noise in the residual {noise.sum():.2f}', flush=True)
img = np.load(T / 'pool.npz')['images'][:2748][ids].astype('f4') / 255
n = len(ids); rng = np.random.default_rng(0); half = rng.permutation(n); A, B = half[:n // 2], half[n // 2:]
def loo(D2, h, k):                                                           # kernel regression of the residual, every character from the others
    Kn = np.exp(-D2 / (h * h)); np.fill_diagonal(Kn, 0)
    if k:
        th = -np.partition(-Kn, k, 1)[:, k:k + 1]; Kn = Kn * (Kn > th)
    return Kn @ R / (Kn.sum(1, keepdims=True) + 1e-9), Kn.sum(1)
def d2(X):
    s = (X * X).sum(1); return (s[:, None] + s[None] - 2 * X @ X.T).clip(0)
def gain(Rh, sel, shrink=None):                                              # share of the model error removed on the characters sel, with one shrinkage factor per direction fitted on the others
    oth = np.setdiff1d(np.arange(n), sel)
    b = (Rh[oth] * R[oth]).mean(0) / ((Rh[oth]**2).mean(0) + 1e-9); b = np.clip(b, 0, 2)
    new = ((R[sel] - b * Rh[sel])**2).mean(0) - noise
    return 1 - new.sum() / ((R[sel]**2).mean(0) - noise).sum(), b
feats = {}
for s in (1.5, 3):
    feats[f'whole picture, blur {s}'] = gaussian_filter(img, (0, s, s)).reshape(n, -1)
feats['predicted responses'] = P / np.sqrt((P**2).mean(0))[None] * np.sqrt(np.maximum(g * g * ((P - am)**2).mean(0), 1e-6))[None]
best = {}
for name, X in feats.items():
    D2 = d2(X); md = np.median(np.sort(D2, 1)[:, 1])                         # typical squared distance to the nearest neighbour
    for h2 in (.25, .5, 1, 2, 4):
        for k in (0, 5, 20):
            Rh, _ = loo(D2, np.sqrt(h2 * md), k); ga, _ = gain(Rh, A)
            if name not in best or ga > best[name][0]:
                best[name] = (ga, h2, k)
    ga, h2, k = best[name]; Rh, _ = loo(D2, np.sqrt(h2 * md), k); gb, _ = gain(Rh, B)
    feats[name] = (X, D2, md, h2, k, Rh)
    print(f'{name:28s} chosen width {h2} neighbours {k or "all"}: share of the model error removed, tuning half {ga:+.3f}, OTHER HALF {gb:+.3f} | {time.time() - t0:.0f}s', flush=True)
# regions: similarity inside each cell of a 3 x 3 grid (blur 1.5), per response direction the best cell or the whole picture, chosen on half A
bl = gaussian_filter(img, (0, 1.5, 1.5)); cells = []
for gy in range(3):
    for gx in range(3):
        y0, x0 = gy * 16, gx * 16                                             # overlapping cells of 32 x 32
        X = bl[:, y0:y0 + 32, x0:x0 + 32].reshape(n, -1); D2 = d2(X); md = np.median(np.sort(D2, 1)[:, 1]) + 1e-6
        cand = [(gain(loo(D2, np.sqrt(h2 * md), 20)[0], A)[0], h2) for h2 in (.5, 1, 2, 4)]
        h2 = max(cand)[1]; cells.append(loo(D2, np.sqrt(h2 * md), 20)[0])
        print(f'  cell {gy},{gx}: width {h2}, tuning half {max(cand)[0]:+.3f}', flush=True)
cells.append(feats['whole picture, blur 1.5'][5]); cells.append(feats['predicted responses'][5])
C = np.stack(cells)                                                          # sources x characters x directions
# stacking per direction: ridge of the residual on the 11 sources, fitted on half A, judged on half B (and the reverse)
tot = []
for fit, sel in ((A, B), (B, A)):
    new = 0.
    for d in range(M):
        X = C[:, fit, d].T; w = np.linalg.solve(X.T @ X + 1e-2 * len(fit) * np.eye(X.shape[1]) * (X**2).mean(), X.T @ R[fit, d])
        new += ((R[sel, d] - C[:, sel, d].T @ w)**2).mean() - noise[d]
    tot.append(1 - new / ((R[sel]**2).mean(0) - noise).sum())
print(f'regions stacked per direction: share of the model error removed on the other half {tot[0]:+.3f} / {tot[1]:+.3f}')
print(f'so the share of the repeatable response explained would go from {1 - err.sum() / sig.sum():.3f} to about {1 - (1 - np.mean(tot)) * err.sum() / sig.sum():.3f} | {time.time() - t0:.0f}s')
