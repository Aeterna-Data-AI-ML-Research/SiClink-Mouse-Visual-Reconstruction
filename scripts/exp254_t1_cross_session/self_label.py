"""EXP254: refine our own (EXP243) Task 1 labels with cross-session templates. The v10 answers are used only for the final comparison."""
import sys, time
import numpy as np
from scipy.special import logsumexp
from xday import OUT, X2, N, load, solve
from xday2 import Map
e = np.load(X2 / 'ours_t1t2.npz'); v = np.load(X2 / 'v10_t1t2.npz'); f = lambda x: (x >= 128).astype('B') * 255
g = np.unique(f(e['task1_mice1_session2']).reshape(340, -1), axis=0); assert len(g) == 340; d = {x.tobytes(): i for i, x in enumerate(g)}; idx = lambda x: np.array([d.get(y.tobytes(), -1) for y in x])
for m in (sys.argv[1:] or ('mice1', 'mice2')):
    t0 = time.time(); tr, t1 = load(m); av = t1.mean(2); E = np.stack([idx(f(e[f'task1_{m}_session{s}'])) for s in range(1, 5)]); V = np.stack([idx(v[f'task1_{m}_session{s}']) for s in range(1, 5)]); maps = [Map(tr, s, np.arange(N)).fit(1., 25) for s in range(4)]; Y = E.copy(); acc = .93 if m == 'mice1' else .8
    print(m, 'outside our gallery', (E < 0).sum(), '(v10', (V < 0).sum(), ') | start: equal to v10', (E == V).mean(1).round(3).tolist(), flush=True)
    for it in range(8):
        T = np.stack([np.stack([av[s][Y[s] == c].mean(0) if (Y[s] == c).any() else av[s].mean(0) for c in range(340)]) for s in range(4)]); new = Y.copy()
        for M in maps:
            s = M.s; L = M.ll(av[s], [T[k] for k in M.o], 20, center=True); t = min((1, 1.5, 2, 3, 5), key=lambda t: -np.mean((L / t)[np.arange(340), np.maximum(Y[s], 0)] - logsumexp(L / t, axis=1))); Q = L / t - logsumexp(L / t, axis=1, keepdims=True)
            k = np.flatnonzero(E[s] >= 0); Q[k, E[s][k]] += np.log(acc * 339 / (1 - acc)); new[s] = solve(Q)
        ch = int((new != Y).sum()); Y = new; print('  round', it, 'changed', ch, 'equal to v10', (Y == V).mean(1).round(3).tolist(), flush=True)
        if not ch: break
    np.savez(OUT / f'self_{m}.npz', labels=Y, gallery=g, start=E, v10=V); print('  ', round(time.time() - t0), 's')
