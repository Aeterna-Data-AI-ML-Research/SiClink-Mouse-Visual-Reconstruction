# Task-2 style holdout: session 4 is the unseen day (4 anonymous repeats per glyph). Links come from sessions 1-3 only.
import sys
import numpy as np
import em
from em import G, ROW
m = sys.argv[1]
def grp(s):
    z = np.load(f'train_{m}_{s}.npz'); o = np.argsort(z['y'], kind='stable'); C = z['C']; U = C.shape[1]
    X = np.stack([np.sqrt(C[..., a:a + 6].sum(-1, dtype=np.float32) + .375) for a in range(8, 50, 6)], -1).reshape(4 * G, -1)[o]
    X = (X - X.mean(0)) / (X.std(0) + 1e-3); X = X.reshape(G, 4, -1); M = X.mean(1); return M - M.mean(0), (X - M[:, None]).reshape(4 * G, -1)
def decode(src, tgt):    # Gaussian template decoder with noise whitening and signal shrinkage; no target labels used
    Ms = [D[s][0] for s in src]; R = np.vstack([D[s][1] for s in src]); N = R.T @ R / (len(R) * .75); N = .7 * N + .3 * np.diag(np.diag(N))
    e, V = np.linalg.eigh(N); Wh = V / np.sqrt(e); T = [x @ Wh for x in Ms]; x = D[tgt][0] @ Wh; mu = np.mean(T, 0); k = len(src)
    Sg = sum(T[i].T @ T[j] for i in range(k) for j in range(k) if i != j) / (G * k * (k - 1)); lam, E = np.linalg.eigh((Sg + Sg.T) / 2); lam = lam.clip(0)
    keep = lam > .01; E, lam = E[:, keep], lam[keep]; nt = 1 / (4 * k) + .02; pv = lam * nt / (lam + nt) + .25 + .03; mu = mu @ E * (lam / (lam + nt)); x = x @ E
    return (x / pv) @ mu.T - .5 * (mu ** 2 / pv).sum(1)[None]
def sink(L, n=30):
    L = L - L.max(1, keepdims=True); K = np.exp(L); c = np.ones(G)
    for _ in range(n): r = 1 / (K @ c); c = 1 / (r @ K)
    return (r[:, None] * K * c).astype(np.float32)
def order(P, rho, LR):   # log evidence for (group a = glyph g) from its outgoing and incoming links
    ev = np.zeros((G, G), np.float32)
    for A, Q in ((LR @ rho, P), (LR.T @ rho, P.T)):
        g, h = np.where(Q > .03); w = Q[g, h]
        for k in range(0, len(g), 4000): np.add.at(ev.T, g[k:k + 4000], np.log1p(w[k:k + 4000, None] * (A[:, h[k:k + 4000]].T - 1)))
    return ev
if __name__ == '__main__':
    D = {s: grp(s) for s in range(1, 5)}; I = np.arange(G)
    nll = lambda L, t: -np.log(sink(t * L)[I, I] + 1e-12).mean(); cal = decode([1, 2], 3); ts = (.3, .45, .6, .8, 1., 1.3); t = ts[int(np.argmin([nll(cal, q) for q in ts]))]
    L = t * decode([1, 2, 3], 4); base = sink(L)
    np.save('pi_flat4%s.npy' % m, np.full((G, G), ROW / G, np.float32)); S = em.rec((f'{m}_4', 'flat4%s' % m)); LR = np.exp(S); np.fill_diagonal(LR, 1); LR /= LR.mean(1, keepdims=True); LR /= LR.mean(0, keepdims=True)
    pi = np.load('pi_h4.npy'); s = np.random.default_rng(0).permutation(G)
    def acc(r): k = (r > r[I, I][:, None]).sum(1); return f'top1 {np.mean(k==0)*100:.2f}%  top5 {np.mean(k<5)*100:.2f}%  nll {-np.log(r[I,I]+1e-12).mean():.3f}'
    print(m, 'temperature (fitted on day 3)', t); print(m, 'baseline              ', acc(base))
    for nm, P in (('+ order links         ', pi), ('+ reversed links      ', pi.T), ('+ scrambled links     ', pi[s][:, s])):
        r = base
        for _ in range(3): r = sink(L + order(P, r, LR))
        print(m, nm, acc(r)); np.save(f'rho_{m}_{nm.split()[1]}.npy', r)
    np.save(f'rho_{m}_base.npy', base)
