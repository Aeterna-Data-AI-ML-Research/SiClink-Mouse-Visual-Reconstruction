"""EXP262: which parts do the clearest pairs of slotdiag.py name? For every shape the belief over PARTS per place, summed over all edges and drawings (temperature 1.5): parts that hold more than half the belief.
A DIAGNOSIS on this computer, nothing is fed back.      usage: slotnames.py mouse"""
import sys, collections
import numpy as np
import slotdiag as s
q, m, K, parts, FR = s.q, s.m, s.K, s.parts, s.FR; y = q * s.W - s.c0; n = len(y)
tot = {l: np.zeros((n, K if l < 2 else len(FR), K)) for l in range(3)}; cst = np.full(n, -1e9)
for r in range(2):
    for (a, l, i, j, p, t) in s.grp:
        A = s.SA[p:p + 1] if l == 2 else s.SA[p:p + K]; B = s.SB[t:t + K]; G = A @ B.T; e = ((y @ A.T - .5 * (A**2).sum(1))[:, :, None] + (y @ B.T - .5 * (B**2).sum(1))[:, None] - G[None]) / 1.5
        if r == 0: cst = np.maximum(cst, e.reshape(n, -1).max(1)); continue
        x = np.exp(e - cst[:, None, None]) / (28 if l < 2 else 14 / 14) / (3 if l < 2 else 2)
        if l < 2: tot[l] += x
        else: tot[2][:, i] += x[:, 0]
Z = sum(t.sum((1, 2)) for t in tot.values()); L = np.array([tot[l].sum((1, 2)) / Z for l in range(3)]).T; mis = ((y**2).sum(1) - 2 * 1.5 * cst) / 300
rows = []; cnt = [collections.Counter() for _ in range(6)]
for i in range(n):
    l = int(L[i].argmax()); t = tot[l][i] / tot[l][i].sum(); a, b = t.sum(1), t.sum(0); f = FR if l == 2 else parts
    for k in np.flatnonzero(a > .02): cnt[2 * l][f[k]] += a[k]
    for k in np.flatnonzero(b > .02): cnt[2 * l + 1][parts[k]] += b[k]
    rows.append((L[i, l] * a.max() * b.max(), i, l, L[i, l], [(f[k], a[k]) for k in np.argsort(-a)[:3]], [(parts[k], b[k]) for k in np.argsort(-b)[:3]], mis[i], t.max()))
rows.sort(reverse=True); g = lambda v: ' '.join(f'{c}{100 * p:.0f}' for c, p in v)
print(m, 'shapes with a clear layout (>80%):', {('beside', 'above', 'frame')[l]: int((L[:, l] > .8).sum()) for l in range(3)}, '| clear first part (>50%)', sum(r[4][0][1] > .5 for r in rows), '| clear second part', sum(r[5][0][1] > .5 for r in rows))
for r in rows[:44]: print(f'   #{r[1]:3d} {("beside", "above", "frame")[r[2]]:6s} {100 * r[3]:3.0f}% | {g(r[4]):22s} | {g(r[5]):22s} | misfit {r[6]:.2f}')
for k, nme in enumerate(('beside, left', 'beside, right', 'above, top', 'above, bottom', 'frame', 'inside')): print(f'   {nme:14s} ' + ' '.join(f'{c}{v:.0f}' for c, v in cnt[k].most_common(45)))
