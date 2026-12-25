"""EXP256: how long does brain state last? State correlation between positions 1, 2, 3, ... links apart, in the reference recording.

Links from all8.py (p > .5). Chains of k links are right with probability of about the product of the link probabilities, so correlations are
also shown divided by that product. usage: lag.py score_tag"""
import sys
import numpy as np
import torch
from nce import Rec, OUT, dev
from slow import counts, groups, residual, state_pair
from tok import tokens, G, C1

tag = sys.argv[1]
z = np.load(OUT / f'links_{tag}_all.npz')
p, j = z['p'], z['j']
m, s = 'mice1', 3
r = Rec(m, s)
t = tokens(m, s, r.label, r.kind)
o = np.argsort(np.where(t < 0, 9999, t), kind='stable')[:(t >= 0).sum()]
_, zb, c = state_pair(r, (0, 250), (0, 250))
z = zb.cpu().numpy()[o][:, :10]
z = (z - z.mean(0)) / z.std(0)
print('state directions, correlation inside a trial', c[:10].cpu().numpy().round(2))
for thr in (.5, .75):
    a = np.flatnonzero(p > thr)
    b, w = a.copy(), np.ones(len(a))
    print(f'links with p > {thr}: {len(a)}')
    for lag in range(1, 7):
        ok = p[b] > thr
        a, b, w = a[ok], b[ok], w[ok]
        w = w * p[b]
        b = j[b]
        if len(a) < 30:
            break
        q = (z[a] * z[b]).mean(0)
        print(f'  lag {lag}: n={len(a):5d}, chain right {w.mean():.2f} | r {q.round(2)} | corrected {(q / w.mean()).round(2)}')
# distribution of the main state variables: smooth or switching?
for d in range(3):
    print('state', d + 1, 'deciles', np.percentile(z[:, d], [5, 20, 35, 50, 65, 80, 95]).round(2))
