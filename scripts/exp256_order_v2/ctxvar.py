"""EXP256: compare ways of scoring trial against position. usage: ctxvar.py mouse. All numbers: nats on repeat-3 trials of unseen characters among the known positions of
the same recording and fold (about 2,700). 'together' = with neighbour networks and decoder, weights fitted on half of the characters, scored on the other half."""
import sys, numpy as np, torch
from nce import OUT, Rec, dev; from passchain import G, P; from joint import T3
m = sys.argv[1]; Z = np.load(OUT / f'ctxdump_{m}.npz'); XX, YY = (torch.as_tensor(Z[k]).to(dev).float() for k in ('XX', 'YY')); FF, KK, lam = torch.as_tensor(Z['FF'], device=dev), Z['KK'], float(Z['lam']); J = np.load(OUT / 'joint_h6.npz'); nx = np.where(J['p'] > .5, J['j'], -1); pv = np.full_like(nx, -1)
for p in range(P): g = np.where(nx[p] >= 0)[0]; pv[p, nx[p, g]] = g
D = XX.shape[1]; R = torch.as_tensor(KK[0], device=dev); fits = {}
def gram(X): return [((X[FF == f].T @ X[FF == f]).cpu().double(), (X[FF == f].T @ YY[FF == f]).cpu().double()) for f in range(4)]
def ridge(X, lam):  # lam: number or vector
    g = gram(X); A, B = sum(q[0] for q in g), sum(q[1] for q in g); M = torch.zeros_like(YY); L = torch.diag(torch.as_tensor(lam).double() * torch.ones(X.shape[1], dtype=torch.double)); W = []
    for f in range(4): w = torch.linalg.solve(A - g[f][0] + L, B - g[f][1]).float().to(dev); W.append(w); M[FF == f] = X[FF == f] @ w
    return M, W
# neighbour networks and decoder for the evaluation sets
sets = []
for r in range(4):
    z = np.load(OUT / f'twf6h_{m}_{r+1}.npz'); lab, kind = z['label'], z['kind']; i = np.where(kind == 0)[0]; tr = i[np.argsort(lab[i], kind='stable')]; a, b = (torch.as_tensor(z[k][tr]).to(dev) for k in 'ab'); held = torch.log(torch.as_tensor(np.load(T3 / f'post_f_all3_{m}_{r}.npy').astype('f4'), device=dev) + 1e-7); rows = np.where(KK[0] == r)[0]; at = np.full(G * P, -1); at[KK[1, rows]] = KK[2, rows]
    for f in range(4):
        c = rows[FF.cpu().numpy()[rows] == f]; t = np.where(KK[2, c] % 4 == 3)[0]; g = np.random.default_rng(f).permutation(len(t))[:500]; t = t[g]; pos = KK[1, c]; q = pos // P if False else pos % G; pp = pos // G
        l, n = pv[pp, q], nx[pp, q]; tl, tn = np.where(l >= 0, at[pp * G + l], -1), np.where(n >= 0, at[pp * G + n], -1); T = torch.as_tensor(KK[2, c[t]], device=dev); tl, tn = (torch.as_tensor(x, device=dev) for x in (tl, tn))
        def nrm(M): return M - torch.logsumexp(M, 1, keepdim=True) + np.log(M.shape[1])
        def bal(M):
            v = torch.zeros(M.shape[1], device=dev)
            for _ in range(4): u = -torch.logsumexp(M + v, 1); v = -torch.logsumexp(M + u[:, None], 0) + np.log(M.shape[0] / M.shape[1])
            return M + u[:, None] + v + np.log(M.shape[1])
        f1 = bal(b[T] @ a[tl.clamp_min(0)].T).clamp(-8, 8) * (tl >= 0); f2 = bal(a[T] @ b[tn.clamp_min(0)].T).clamp(-8, 8) * (tn >= 0); sets.append((torch.as_tensor(c, device=dev), torch.as_tensor(t, device=dev), torch.stack([f1, f2, held[T // 4][:, torch.as_tensor(q, device=dev)]])))
def judge(name, score, show=True):
    """score(c, t) -> [trials t, candidates c]"""
    C = [torch.cat([score(c, c[t])[None], e]) for c, t, e in sets]; h = [(torch.arange(len(t)) % 2 == 0) for c, t, e in sets]
    def nat(w, which): return torch.stack([(lambda M, k: (torch.log_softmax(M, 1)[k, t[k]] + np.log(M.shape[1])).mean())(torch.tensordot(w, c, 1), torch.where(q == which)[0].to(dev)) for c, q, (_, t, _) in zip(C, h, sets)]).mean()
    tot = []; ws = []
    for side in (True, False):
        w = torch.tensor([.4, .6, .6, .8], device=dev, requires_grad=True); opt = torch.optim.LBFGS([w], max_iter=25, line_search_fn='strong_wolfe')
        def cl(): opt.zero_grad(); l = -nat(w, side); l.backward(); return l
        opt.step(cl); tot.append(float(nat(w.detach(), not side))); ws.append(w.detach().cpu().numpy())
    al = max(float((nat(torch.tensor([s, 0, 0, 0.], device=dev), True) + nat(torch.tensor([s, 0, 0, 0.], device=dev), False)) / 2) for s in (.2, .3, .4, .5, .7, 1.)); print(f'{name:46s} alone {al:.3f} | together {np.mean(tot):.3f} | weights {np.round(np.mean(ws, 0), 2)}', flush=True); return np.mean(tot)
def white(E, eps=.02): e, v = torch.linalg.eigh((E.T @ E / len(E)).cpu().double() + eps * torch.eye(E.shape[1], dtype=torch.double)); return (v @ torch.diag(e**-.5) @ v.T).float().to(dev)
def gauss(M): W = white(YY - M); y, mu = YY @ W, M @ W; return lambda c, t: y[t] @ mu[c].T - .5 * (mu[c]**2).sum(1)
def cca(M, k=None, shr=1.):
    """canonical directions between cross-fitted prediction and trial; Gaussian likelihood ratio with the measured correlations (2-fold by character)"""
    Sy, Sm = white(YY), white(M - M.mean(0), .02 * float(M.var())); y, mm = YY @ Sy, (M - M.mean(0)) @ Sm; out = {}
    for side in (0, 1):
        a = FF % 2 == side; u, s, vt = torch.linalg.svd((mm[a].T @ y[a] / a.sum()).cpu()); u, v = u.to(dev), vt.T.to(dev); b = ~a; p, q = mm @ u, y @ v; rho = ((p[b] * q[b]).mean(0) / (p[b].std(0) * q[b].std(0))).clamp(0, .97) * shr; rho = torch.where(rho > .015, rho, 0.); out[side] = (p / p[a].std(0), q / q[a].std(0), rho)
    def f(c, t):  # rows of fold parity x use directions from the other parity; correlations measured there too
        side = 1 - int(FF[c[0]] % 2); p, q, r = out[side]; P_, Q_ = p[c], q[t]; d = 1 - r**2; return (Q_ * r / d) @ P_.T - .5 * (P_**2 * (r**2 / d)).sum(1)
    return f, [int((o[2] > 0).sum()) for o in out.values()], out[0][2][:8].cpu().numpy().round(2)
if __name__ == '__main__':
    M, _ = ridge(XX, lam); judge('Gaussian, current', gauss(M)); f, n, top = cca(M); judge(f'canonical, {n} directions {top[:4]}', f)
    for mul in (.3, 3.): M2, _ = ridge(XX, lam * mul); f, n, top = cca(M2); judge(f'canonical, ridge x{mul}', f)
    # own response and neighbours predicted separately, penalties of their own
    U = YY.shape[1] // 6; own = slice(D - 6 * U, D); 
    for a, b in ((1., .1), (1., .3), (1., 3.), (.3, .1)):
        l = torch.ones(D) * lam * a; l[own] = lam * b; M3, _ = ridge(XX, l); f, n, top = cca(M3); judge(f'canonical, penalty neighbours x{a} own x{b}', f)
