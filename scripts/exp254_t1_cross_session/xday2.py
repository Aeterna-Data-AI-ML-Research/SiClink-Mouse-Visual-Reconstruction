"""EXP254 v2: as xday.py, with noise-whitened reduced-rank maps. Rank and regularisation are chosen on known training glyphs only."""
import sys, time
import numpy as np
from xday import OUT, N, load, within, shrink, solve, sinkhorn, labels


def white(C, a):
    ev, V = np.linalg.eigh(shrink(C, a)); return (V / np.sqrt(ev)) @ V.T


class Map:
    """target session s from the average of the other three; both sides whitened by their trial noise"""
    def __init__(self, tr, s, fit, a=.1):
        self.o = o = [k for k in range(4) if k != s]; self.s = s; self.Py = white(within(tr[s][fit]), a); self.Px = [white(within(tr[k][fit]), a) for k in o]
        x = [tr[k][fit].mean(1) for k in o]; self.mx = [q.mean(0) for q in x]; y = tr[s][fit].mean(1); self.my = y.mean(0)
        self.x = np.concatenate([(q - m) @ P for q, m, P in zip(x, self.mx, self.Px)], 1); self.y = (y - self.my) @ self.Py; n = len(fit)
        self.vx = (self.x**2).mean(0); G = self.x @ self.x.T if self.x.shape[1] > n else None
        self.Sxx = self.x.T @ self.x / n; self.C = self.x.T @ self.y / n; self.n = n; self.e, self.V = np.linalg.eigh(self.Sxx); self.VC = self.V.T @ self.C

    def fit(self, lam, K):
        W = self.V @ (self.VC / (self.e + lam)[:, None]); P = self.x @ W; _, _, R = np.linalg.svd(P, full_matrices=False); R = R[:K]; self.W, self.R = W @ R.T, R
        # honest residual covariance through 5-fold refits
        f = np.arange(self.n) % 5; E = np.zeros((K, K))
        for k in range(5):
            t, h = f != k, f == k; S = self.Sxx * self.n - self.x[h].T @ self.x[h]; c = self.C * self.n - self.x[h].T @ self.y[h]
            w = np.linalg.solve(S / t.sum() + lam * np.eye(len(S)), c / t.sum()) @ R.T; r = self.y[h] @ R.T - self.x[h] @ w; E += r.T @ r
        self.E = E / self.n; return self

    def ll(self, y, x, n_tgt, center=False):
        """y [i, D] target averages, x list of three [c, D] source averages; the residual includes 1/4 trial noise, corrected to 1/n_tgt"""
        a = ((y - (y.mean(0) if center else self.my)) @ self.Py) @ self.R.T; b = np.concatenate([(q - (q.mean(0) if center else m)) @ P for q, m, P in zip(x, self.mx, self.Px)], 1) @ self.W
        E = self.E - np.eye(len(self.E)) * (1 / 4 - 1 / n_tgt) * .9; ev, V = np.linalg.eigh(E); L = V / np.sqrt(np.maximum(ev, .03)); a, b = a @ L, b @ L
        return -.5 * ((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T)


if __name__ == '__main__':
    ar = np.arange(340)
    for m in (sys.argv[1:] or ('mice1', 'mice2')):
        t0 = time.time(); tr, t1 = load(m); rng = np.random.default_rng(0); val = rng.permutation(N)[:340]; fit = np.setdiff1d(np.arange(N), val); best = {}
        maps = [Map(tr, s, fit) for s in range(4)]
        for lam in (2., 5., 15.):
            for K in (15, 25, 40):
                acc = []
                for M in maps:
                    M.fit(lam, K); L = M.ll(tr[M.s][val].mean(1), [tr[k][val].mean(1) for k in M.o], 4); acc.append(((L.argmax(1) == ar).mean(), (solve(L) == ar).mean()))
                best[lam, K] = np.mean([a[1] for a in acc]); print(m, 'control lam', lam, 'rank', K, 'top-1', np.round([a[0] for a in acc], 3).tolist(), 'one-to-one', np.round([a[1] for a in acc], 3).tolist(), flush=True)
        lam, K = max(best, key=best.get); V, E, g = labels(m); av = t1.mean(2); out = dict(lam=lam, K=K)
        T = np.stack([np.stack([av[s][V[s] == c].mean(0) if (V[s] == c).any() else av[s].mean(0) for c in range(340)]) for s in range(4)])
        for M in maps:
            s = M.s; M.fit(lam, K); L = M.ll(av[s], [T[k] for k in M.o], 20, center=True); h = solve(L); v, e = V[s], E[s]; dis = v != e; out[f'll{s}'] = L
            print(f'  session{s+1}: top-1 = v10 {(L.argmax(1) == v).mean():.3f}, one-to-one = v10 {(h == v).mean():.3f}, = ours {(h == e).mean():.3f} | the {dis.sum()} where v10 and ours differ: v10 {(h[dis] == v[dis]).sum()}, ours {(h[dis] == e[dis]).sum()} | overrules both on {(h[~dis] != v[~dis]).sum()} of {(~dis).sum()}', flush=True)
        np.savez(OUT / f'll2_{m}.npz', **out); print('  ', round(time.time() - t0), 's', flush=True)
