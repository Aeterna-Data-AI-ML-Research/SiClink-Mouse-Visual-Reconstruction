"""EXP254: combine cross-session template evidence with the v10 and EXP243 Task 1 labels under the one-to-one constraint.

Template scores are tempered so their likelihood of the v10 labels is maximal (the labels are ~97% right). Label priors are the
log-odds of assumed accuracies. Templates are rebuilt from the updated labels for a few rounds; a session never sees its own labels.
Stability: a switch is reported with its support under other assumed accuracies and other ranks. No ground truth exists here.
"""
import sys, time
import numpy as np
from scipy.special import logsumexp
from xday import OUT, N, load, solve, labels
from xday2 import Map
acc_v = dict(mice1=.985, mice2=.965); acc_e = dict(mice1=.965, mice2=.85); sw = {}
for m in (sys.argv[1:] or ('mice1', 'mice2')):
    t0 = time.time(); tr, t1 = load(m); av = t1.mean(2); V, E, g = labels(m); maps = [Map(tr, s, np.arange(N)) for s in range(4)]; votes = {}
    for K in (15, 25, 40):
        for M in maps: M.fit(1., K)
        for scale in (.7, 1.):
            Y = V.copy()
            for it in range(3):
                T = np.stack([np.stack([av[s][Y[s] == c].mean(0) if (Y[s] == c).any() else av[s].mean(0) for c in range(340)]) for s in range(4)]); new = Y.copy(); temps = []
                for M in maps:
                    s = M.s; L = M.ll(av[s], [T[k] for k in M.o], 20, center=True); grid = np.array([1, 1.5, 2, 3, 4, 6, 9, 13, 20.])
                    nll = [-np.mean((L / t)[np.arange(340), V[s]] - logsumexp(L / t, axis=1)) for t in grid]; t = grid[int(np.argmin(nll))]; temps.append(t); Q = L / t
                    Q = Q - logsumexp(Q, axis=1, keepdims=True); Q[np.arange(340), V[s]] += scale * np.log(acc_v[m] * 339 / (1 - acc_v[m])); k = E[s] >= 0; Q[np.flatnonzero(k), E[s][k]] += scale * np.log(acc_e[m] * 339 / (1 - acc_e[m])) * .7
                    new[s] = solve(Q)
                if (new == Y).all(): break
                Y = new
            for s in range(4):
                for i in np.flatnonzero(Y[s] != V[s]): votes.setdefault((s, int(i), int(Y[s][i])), []).append((K, scale))
            print(m, 'rank', K, 'prior scale', scale, 'temps', temps, 'switched per session', (Y != V).sum(1).tolist(), 'to our label', [(int(((Y[s] != V[s]) & (Y[s] == E[s])).sum())) for s in range(4)], flush=True)
    stable = {k: v for k, v in votes.items() if len(v) >= 5}; print(m, 'proposed', len(votes), 'stable in at least 5 of 6 settings', len(stable), 'of which our label', sum(E[s][i] == c for s, i, c in stable), round(time.time() - t0), 's')
    sw[m] = np.array(sorted(stable), int).reshape(-1, 3)
    for s, i, c in sorted(stable): print('   session', s + 1, 'sample', i, 'v10', V[s][i], '->', c, 'ours', E[s][i], flush=True)
    np.savez(OUT / f'switch_{m}.npz', switches=sw[m], gallery=g, v10=V, ours=E)
