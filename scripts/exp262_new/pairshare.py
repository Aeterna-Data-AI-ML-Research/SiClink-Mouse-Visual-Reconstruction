"""EXP262: made-up pairs again (synth.py, predictions cloud13), now with the corrected model error and as SHARES: how much of the real shapes' belief goes to pairs drawn in each way, against all other practice pictures (equal total weight), and which parts?
Yardsticks: shapes simulated from the way of drawing with the true pair struck out AND every pair that shares neither... (only the exact picture is out); ordinary light characters.
A DIAGNOSIS on this computer, nothing is fed back.      usage: pairshare.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; D = Path('/tmp/siclink262'); rng = np.random.default_rng(0)
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); Q, noise = d['Q'].astype('f4'), d['noise']
D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / 5)
l_, q_ = np.linalg.eigh(C0); L = np.linalg.cholesky(np.linalg.inv(D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_ + np.diag(noise**2 / 20))).astype('f4')
z = np.load(D / 'synth.npz'); v, a, b, op, ex = z['variant'], z['a'], z['b'], z['op'], z['exists']; ink = (z['images'] >= 128).mean((1, 2))
X = np.load(R / f'runs/exp262/cloud13/hvP_{m}_1.npy').astype('f4') @ L; assert len(X) == len(v)
P = np.load(D / f'up_b/b_{m}.npz')['P'].astype('f4') @ L; w = np.load(D / 'up_b/b_img.npz'); lab, fam = w['lab'].astype(int), [str(x) for x in w['fam']]; kb = np.unpackbits(w['bits'], axis=1).mean(1)
S = {k: np.flatnonzero((lab == fam.index(k)) & (kb < .21)) for k in ('font', 'rare', 'GlyphWiki', 'new pairs', 'strokes out')}; S = {k: rng.choice(j, min(len(j), 20000), replace=False) for k, j in S.items()}
NAMES = ['squeezed, small gap', 'squeezed, larger gap', 'half size, small gap', 'half size, larger gap', 'squeezed, usual stroke', 'wider stock, squeezed']
ev = lambda q, W: (q @ W.T - .5 * (W**2).sum(1)) / 1.5
def lme(a): x = a.max(-1, keepdims=True); return x[..., 0] + np.log(np.exp(a - x).mean(-1))
def shares(q, out=None, src=None):
    l = []
    for i, W in [(np.flatnonzero(v == k), X) for k in range(6)] + [(j, P) for j in S.values()]:
        e = ev(q, W[i])
        if out is not None and W is src: e[((W[out][:, None] - W[i][None])**2).sum(-1) < 12] = -1e9
        l.append(lme(e))
    l = np.array(l).T; l = np.exp(l - l.max(1, keepdims=True)); pi = np.full(l.shape[1], 1 / l.shape[1])
    for _ in range(400): r = pi * l; r /= r.sum(1, keepdims=True); pi = (r.sum(0) + .2) / (len(l) + .2 * len(pi))
    return pi
K = NAMES + list(S); f = lambda p: ' | '.join(f'{k[:21]} {x:3.0%}' for k, x in zip(K, p))
print(m, 'pictures', [int((v == k).sum()) for k in range(6)], 'ink', [round(float(ink[v == k].mean()), 3) for k in range(6)]); print('   REAL                          ', f(shares(Q @ L)))
for k in (0, 2, 4, 5): i = rng.choice(np.flatnonzero(v == k), 300, replace=False); print(f'   sim. {NAMES[k]:26s}', f(shares(X[i] + rng.normal(size=(300, 300)).astype('f4'), i, X)))
for k in ('font', 'rare', 'GlyphWiki'): i = rng.choice(S[k], 300, replace=False); print(f'   sim. {k:26s}', f(shares(P[i] + rng.normal(size=(300, 300)).astype('f4'), i, P)))
