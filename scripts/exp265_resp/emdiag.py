"""EXP265, diagnosis on the Mac (Task 4 test recordings, nothing is fed back): what would learning the weights of the kinds of practice pictures from the 300 real responses change?
Input: /tmp/siclink262/kindmass_{tag}_{mouse}.npz from post.py kinds=1 (log mass per shape and finer kind, with and without the present weights).
EM for one weight per finer kind: w_g <- w_g * mean over shapes of the posterior share of kind g / prior share. Printed: the kinds that move most, how much belief moves,
and the gain in mean log evidence per shape (nats). The same on random halves of the shapes: does a weight learned on one half raise the evidence of the other?      usage: emdiag.py mouse [tag=k4]"""
import sys
import numpy as np
from scipy.special import logsumexp
m = sys.argv[1]; tag = dict(a.split('=') for a in sys.argv[2:]).get('tag', 'k4')
z = np.load(f'/tmp/siclink262/kindmass_{tag}_{m}.npz'); sub, L, n, w0 = z['sub'], z['without'].astype('f8'), z['n'], z['w']
rr = sub >= 50000                                                            # the rare characters carry their code point as code: one kind (45000)
if rr.any():
    keep = ~rr; sub = np.r_[sub[keep], 45000]; L = np.c_[L[:, keep], logsumexp(L[:, rr], 1)]; n = np.r_[n[keep], n[rr].sum()]; w0 = np.r_[w0[keep], w0[rr].sum()]
G = len(sub); pw = w0 / n                                                    # present weight per picture of each kind
ok = pw > 0; sub, L, n, pw = sub[ok], L[:, ok], n[ok], pw[ok]; G = len(sub)
def em(Ls, lw, steps=200):
    for _ in range(steps):
        a = Ls + lw; r = np.exp(a - logsumexp(a, 1, keepdims=True)); lw = np.log(r.mean(0).clip(1e-12))                # share of belief per kind
        lw = lw - np.log(n)                                                  # back to a weight per picture
        lw = lw - logsumexp(lw + np.log(n))                                  # total prior mass 1
    return lw
def ev(Ls, lw): return logsumexp(Ls + lw, 1).mean()
lw0 = np.log(pw) - logsumexp(np.log(pw) + np.log(n))
post0 = np.exp(L + lw0 - logsumexp(L + lw0, 1, keepdims=True)).mean(0); prior0 = np.exp(lw0) * n
lw1 = em(L, lw0.copy()); prior1 = np.exp(lw1) * n
print(f'{m}: {G} finer kinds, {L.shape[0]} shapes; mean log evidence per shape {ev(L, lw0):.2f} -> {ev(L, lw1):.2f} with learned weights (+{ev(L, lw1) - ev(L, lw0):.2f} nats)')
rng = np.random.default_rng(0); g = []
for _ in range(20):
    p = rng.permutation(L.shape[0]); a, b = p[:150], p[150:]; g.append(ev(L[b], em(L[a], lw0.copy())) - ev(L[b], lw0))
print(f'   learned on one half, judged on the other: +{np.mean(g):.2f} +- {np.std(g):.2f} nats per shape')
name = lambda s: f'kind {s}' if s < 1000 else f'added set {s // 1000 - 45} code {s % 1000}'
od = np.argsort(-prior1)
np.savez(f'/tmp/siclink262/emw_{tag}_{m}.npz', sub=sub, logf=lw1 - lw0, share=prior1)                 # for post.py emw=
print('   kinds by learned share of the prior (learned | present | belief under the present weights | pictures | factor per picture):')
for i in od[:18]:
    print(f'     {name(sub[i]):28s} {prior1[i]:.3f} | {prior0[i]:.3f} | {post0[i]:.3f} | {n[i]:7d} | x{np.exp(lw1[i] - lw0[i]):.2f}')
big = {}
for i in range(G):
    k = 'usual set (font, halves, strokes, 24 families)' if sub[i] < 45 else ['rare Unicode', 'broad set', 'three new kinds', 'programs', 'dense set'][sub[i] // 1000 - 45]
    big.setdefault(k, np.zeros(3)); big[k] += (prior0[i], post0[i], prior1[i])
print('   by set: present prior share | belief under present weights | learned share')
for k, v in big.items(): print(f'     {k:48s} {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f}')
tv = .5 * np.abs(np.exp(L + lw1 - logsumexp(L + lw1, 1, keepdims=True)) - np.exp(L + lw0 - logsumexp(L + lw0, 1, keepdims=True))).sum(1)
print(f'   belief moved between kinds per shape: median {np.median(tv):.2f}, 90% {np.quantile(tv, .9):.2f} (0 = nothing, 1 = everything)')
