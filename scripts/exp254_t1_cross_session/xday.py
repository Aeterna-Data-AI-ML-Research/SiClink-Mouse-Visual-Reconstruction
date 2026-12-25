"""EXP254: re-identify Task 1 samples of one session from the same mouse's other three sessions.

The 340 unseen characters appear once per session with 20 trials. Given (imperfect) labels in three sessions, their averaged
responses predict the fourth session's response to each character. The session's own labels are never used for its templates.
Gaussian model: y_i = W x_c + error, W from training glyphs with the noise of the averages removed.
Control: the same procedure on 340 training glyphs with known truth (4 repeats per session, so much noisier).
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp252_neuroclip_t3'))
from nc import DATA, REPO
OUT = REPO / 'runs/exp254_t1_cross_session'; X2 = REPO / 'runs/exp252_neuroclip_t3'
N, B = 2748, 6
CAT = json.loads((DATA / 'catalog.json').read_text())['blocks']


def counts(m, s, task):
    b = [b for b in CAT if b['mouse'] == m and b['session'] == s and (b.get('task') == task if task != 'train' else b['split'] == 'train')][0]
    U = b['n_units']
    with np.load(DATA / b['path']) as z:
        ptr = z['trial_ptr']; t = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr)); k = (z['spike_samples'].astype('i8') - 1200) // (6300 // B); ok = (k >= 0) & (k < B)
        x = np.bincount((t[ok] * U + z['unit_index'][ok].astype('i8')) * B + k[ok], minlength=(len(ptr) - 1) * U * B).reshape(-1, U * B)
        x = np.sqrt(x + .375).astype('f4')
        if task == 'train': return x[np.argsort(z['target'], kind='stable')].reshape(N, 4, -1)
        return x.reshape(b['n_samples'], -1, U * B)


def load(m):
    p = OUT / f'data_{m}.npz'
    if not p.exists():
        S = [f'session{i}' for i in range(1, 5)]
        np.savez(p, train=np.stack([counts(m, s, 'train') for s in S]), t1=np.stack([counts(m, s, 'task1') for s in S]))
    z = np.load(p); tr, t1 = z['train'], z['t1']; mu = tr.mean((1, 2), keepdims=True); sd = tr.std((1, 2), keepdims=True) + 1e-3
    return (tr - mu) / sd, (t1 - mu) / sd


def within(x):
    r = (x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1]); return r.T @ r / (x.shape[0] * (x.shape[1] - 1))


def shrink(C, a=.05):
    return (1 - a) * C + a * np.diag(np.diag(C))


def model(tr, s, fit, n_src, n_tgt, reps_src=4):
    """W and error covariance for target session s; sources are the average of the other sessions"""
    o = [k for k in range(4) if k != s]; x = tr[o][:, fit].mean((0, 2)); y = tr[s][fit].mean(1); mx, my = x.mean(0), y.mean(0); x = x - mx; y = y - my
    Nx = sum(within(tr[k][fit]) for k in o) / 9.; Ny = within(tr[s][fit]); n = len(fit)          # noise of the average of three sessions, one trial each: /9 per trial
    Sx = shrink(x.T @ x / n) - Nx / 4; Sy = shrink(y.T @ y / n) - Ny / 4; C = y.T @ x / n
    ev, V = np.linalg.eigh(Sx); Sx = (V * np.maximum(ev, 1e-3)) @ V.T
    W = np.linalg.solve(Sx + shrink(Nx) / n_src, C.T).T; E = Sy - W @ C.T; ev, V = np.linalg.eigh((E + E.T) / 2); E = (V * np.maximum(ev, 1e-3)) @ V.T
    return mx, my, W, shrink(E + Ny / n_tgt)


def ll(y, x, M, own=True):
    mx, my, W, E = M; L = np.linalg.cholesky(np.linalg.inv(E)); a = (y - (y.mean(0) if own else my)) @ L; b = ((x - (x.mean(0) if own else mx)) @ W.T) @ L
    return -.5 * ((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T)


def solve(L):
    r, c = linear_sum_assignment(-L); return c


def sinkhorn(L, n=200):
    v = np.zeros(L.shape[1])
    for _ in range(n): u = -logsumexp(L + v, axis=1); v = -logsumexp(L + u[:, None], axis=0)
    return np.exp(L + v + u[:, None])


def labels(m):
    """v10 image index per sample, on a gallery of the distinct v10 characters, and our EXP243 index (-1 when outside it)"""
    v, e = np.load(X2 / 'v10_t1t2.npz'), np.load(X2 / 'ours_t1t2.npz'); A = {(q, s): (v if q == 'v' else e)[f'task1_{m}_session{s}'] for q in 've' for s in range(1, 5)}
    al = np.concatenate([v[k] for k in sorted(v.files) if k.startswith('task1')]).reshape(-1, 4096); g = np.unique(al, axis=0); d = {x.tobytes(): i for i, x in enumerate(g)}
    f = lambda x: np.array([d.get(y.tobytes(), -1) for y in x])
    return np.stack([f(A['v', s]) for s in range(1, 5)]), np.stack([f((A['e', s] >= 128).astype('B') * 255) for s in range(1, 5)]), g


if __name__ == '__main__':
    for m in ('mice1', 'mice2'):
        t0 = time.time(); tr, t1 = load(m); rng = np.random.default_rng(0); val = rng.permutation(N)[:340]; fit = np.setdiff1d(np.arange(N), val); acc = []
        for s in range(4):
            M = model(tr, s, fit, 4, 4); L = ll(tr[s][val].mean(1), tr[[k for k in range(4) if k != s]][:, val].mean((0, 2)), M); acc.append(((L.argmax(1) == np.arange(340)).mean(), (solve(L) == np.arange(340)).mean()))
        print(m, 'control on training glyphs (4 trials): top-1', np.round([a[0] for a in acc], 3).tolist(), 'one-to-one', np.round([a[1] for a in acc], 3).tolist(), flush=True)
        V, E, g = labels(m); out = {}
        T = np.full((4, 340, t1.shape[-1]), np.nan); av = t1.mean(2)
        for s in range(4):
            for c in range(340):
                k = V[s] == c
                if k.any(): T[s, c] = av[s][k].mean(0) - av[s].mean(0)
        for s in range(4):
            o = [k for k in range(4) if k != s]; M = model(tr, s, np.arange(N), 20, 20); x = np.nan_to_num(np.nanmean(T[o], 0)); L = ll(av[s], x, M); h = solve(L); p = sinkhorn(L)
            v, e = V[s], E[s]; dis = v != e; out[f'll{s}'] = L
            print(f'  session{s+1}: templates agree with v10 top-1 {(L.argmax(1) == v).mean():.3f} one-to-one {(h == v).mean():.3f} | with ours {(h == e).mean():.3f} | v10 vs ours differ on {dis.sum()}: templates side with v10 {(h[dis] == v[dis]).sum()}, ours {(h[dis] == e[dis]).sum()} | against both when they agree {(h[~dis] != v[~dis]).sum()} of {(~dis).sum()}', flush=True)
        np.savez(OUT / f'll_{m}.npz', **out); print('  ', round(time.time() - t0), 's', flush=True)
