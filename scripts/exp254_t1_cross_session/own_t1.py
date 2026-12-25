"""EXP254: our own Task 1 decode, EXP232 scores + cross-session templates + one-to-one. The v10 answers are compared only at the end."""
import sys, time, json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from xday import OUT, X2, N, REPO, load, solve, sinkhorn, counts, CAT, DATA
from xday2 import Map
P = np.load(REPO.parent / 'Untitled/runs/exp232_235/public_corrected.npz'); v = np.load(X2 / 'v10_t1t2.npz'); e = np.load(X2 / 'ours_t1t2.npz'); f = lambda x: (x >= 128).astype('B') * 255
g = f(P['pix']); d = {x.tobytes(): i for i, x in enumerate(g)}; idx = lambda x: np.array([d.get(y.tobytes(), -1) for y in x]); u = P['u']; where = {s: (b, i) for b in range(8) for i, s in enumerate(P['ids'][b].tolist())}
G = np.geomspace(1, 10000, 41)
def z(x): return x - logsumexp(x, axis=1, keepdims=True)
def robust(X, H):
    """temperature of X under answers H that are themselves wrong with unknown rate eps (fit jointly)"""
    best = None
    for t in G:
        p = np.concatenate([np.exp(z(x / t))[np.arange(340), h] for x, h in zip(X, H)])
        for eps in (.01, .03, .06, .1, .15, .2, .25, .3, .4, .5):
            ll = np.log((1 - eps) * p + eps / 340).mean()
            if best is None or ll > best[0]: best = (ll, t, eps)
    return best[1:]
for m in (sys.argv[1:] or ('mice1', 'mice2')):
    t0 = time.time(); tr, t1 = load(m); av = t1.mean(2); maps = [Map(tr, s, np.arange(N)).fit(1., 25) for s in range(4)]; D, V, E0 = [], [], []
    for s in range(4):
        k = f'task1_{m}_session{s+1}'; ids = e[k + '_ids'].tolist(); b, r = zip(*[where[i] for i in ids]); assert len(set(b)) == 1; r = np.array(r); b = b[0]
        sc = P['base'][b][r] + 1.5 * P['cnn'][b][r]; D.append(sc); V.append(idx(v[k])); E0.append(P['pred'][b][r]); assert (E0[-1] == idx(f(e[k]))).mean() > .99
    V, E0 = np.stack(V), np.stack(E0); base = [z(x / .12) for x in D]
    Y = np.stack([solve(x) for x in base])
    print(m, 'EXP232 equal to v10', (E0 == V).mean(1).round(3).tolist(), '| one-to-one', (Y == V).mean(1).round(3).tolist(), 'mean max posterior', [round(float(np.exp(x).max(1).mean()), 2) for x in base], flush=True)
    for it in range(6):
        T = np.stack([np.stack([av[s][Y[s] == c].mean(0) for c in range(340)]) for s in range(4)]); L = [z(M.ll(av[M.s], [T[k] for k in M.o], 20, center=True)) for M in maps]
        H = [solve(x) for x in L]                                                       # templates alone: never saw this session's decoder scores
        tb, eb = robust(base, H); tl, el = robust(L, [solve(b) for b in base])
        Q = [z(l / tl) + z(b / tb) for b, l in zip(base, L)]; new = np.stack([solve(q) for q in Q]); ch = int((new != Y).sum()); Y = new
        print('   round', it, 'temperatures: decoder', tb.round(1), 'templates', tl.round(1), 'assumed error rates', eb, el, '| changed', ch, '| equal to v10: templates alone', (np.stack(H) == V).mean(1).round(3).tolist(), 'combined', (Y == V).mean(1).round(3).tolist(), 'mean', (Y == V).mean().round(4), flush=True)
        if not ch: break
    np.savez(OUT / f'own_t1_{m}.npz', labels=Y, post=np.stack([sinkhorn(q) for q in Q]), gallery=g, v10=V, start=E0)
    print('  ', round(time.time() - t0), 's')
