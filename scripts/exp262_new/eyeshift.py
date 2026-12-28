"""EXP262, research only (idea 1 of Gemini 3 Flash and Claude Fable 5.2): does every single trial have its own shift of the picture (eye position)? Labelled training trials of recording 6.
The shift of a trial is judged on half of the neurons and has to improve the likelihood of the trial on the other half. Rest of a trial = response minus the mean of the character's other repeats;
a shift changes the expected response by (prediction for the moved picture) - (prediction for the picture), a ridge map from the blurred picture. Strength changes of the trial (gain, offset) are taken out first.
Control: the shift found for another repeat of the same character.      usage: eyeshift.py mouse"""
import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp
G, m = 2748, sys.argv[1]
p = np.load('/tmp/siclink260/pool.npz')
X = p[[k for k in p.files if p[k].ndim >= 2][0]][:G].reshape(G, 64, 64).astype('f4')
X = X / X.max()
S = [(a, b) for a in range(-12, 13, 3) for b in range(-12, 13, 3)]
f = lambda I: np.stack([gaussian_filter(i, 1.5)[::3, ::3].ravel() for i in I])
F = np.stack([f(np.roll(X, s, (1, 2))) for s in S])                                  # [shift, character, pixels]
o0 = S.index((0, 0))
T = np.load(f'/tmp/siclink260/f_{m}_6.npz')['tr'].astype('f4')
K, U = T.shape[1], T.shape[2] // 12
y = T.mean(1) - T.mean((0, 1))
c = F[o0].mean(0)
fold, D = np.random.default_rng(0).permutation(G) % 5, np.zeros((len(S), G, T.shape[2]), 'f4')
for q in range(5):
    a, b = fold != q, fold == q
    A = (F[o0][a] - c).T @ (F[o0][a] - c)
    B = np.linalg.solve(A + .1 * np.trace(A) / len(A) * np.eye(len(A)), (F[o0][a] - c).T @ y[a])
    D[:, b] = (F[:, b] - F[o0][b]) @ B
r = (T - (T.sum(1, keepdims=True) - T) / (K - 1)) * ((K - 1) / K)**.5
sq = np.array([a * a + b * b for a, b in S], 'f4')
res = {}
for seed in range(4):
    q = np.random.default_rng(seed).permutation(U)
    L = []
    for h in (q[:U // 2], q[U // 2:]):
        h = np.isin(np.arange(U), h).repeat(12)
        e, d, u = r[:, :, h], D[:, :, h], y[:, h]
        C = np.einsum('gka,gkb->ab', e, e) / (G * K)
        ew, eV = np.linalg.eigh(C + .02 * np.trace(C) / len(C) * np.eye(len(C)))
        W = (eV / np.sqrt(ew)).astype('f4')
        e, d, u, one = e @ W, d @ W, u @ W, np.ones(h.sum(), 'f4') @ W
        E = np.stack([u, np.tile(one, (G, 1))], 1)                                   # gain and offset of the trial: projected out
        Q = np.linalg.qr(E.transpose(0, 2, 1))[0]
        e = e - np.einsum('gab,gkb->gka', Q, np.einsum('gab,gka->gkb', Q, e))
        d = d - np.einsum('gab,sgb->sga', Q, np.einsum('gab,sga->sgb', Q, d))
        L.append(np.einsum('sga,gka->gks', d, e, optimize=True) - .5 * (d**2).sum(2).T[:, None])      # log likelihood of every shift against no shift [character, repeat, shift]
    for sig in (1.5, 3, 5, 8, 20):
        pr = -.5 * sq / sig**2
        pr = pr - logsumexp(pr)
        for a, b in ((0, 1), (1, 0)):
            po = L[a] + pr
            po = po - logsumexp(po, 2, keepdims=True)
            g = [logsumexp(z + L[b], 2).mean() for z in (po, np.roll(po, 1, 1), pr[None, None] + 0 * po)]
            res.setdefault(sig, []).append(g)
print(m, U, 'neurons,', G * K, 'trials; gain on the other half of the neurons, nats per trial, against no shift')
for sig, g in res.items():
    g = np.mean(g, 0)
    print(f'  shifts of about {sig:4} pixels: from the same trial {g[0]:+.3f}, from another repeat {g[1]:+.3f}, not knowing the shift {g[2]:+.3f}')
