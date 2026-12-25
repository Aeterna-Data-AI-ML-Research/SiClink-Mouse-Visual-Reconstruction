"""EXP256: learn a session's drift without labels: start from the drift of the other sessions, then EM over 'the trials of a group sit in different passes' (cross-fitted over groups).
usage: dem.py mouse_session ...   saves dem_{mouse}_{session}.npz (ll [trial, pass]); sessions 1-4 are scored against the recovered passes"""
import itertools, sys, time, numpy as np, torch
from nce import OUT, dev; from dtrans import feats, fit, J, names, G, P
PM = torch.as_tensor(list(itertools.permutations(range(P), 4)), device=dev)
def post(L):
    S = L.reshape(G, 4, P); S = sum(S[:, k][:, PM[:, k]] for k in range(4)); w = torch.softmax(S, 1); return torch.stack([torch.stack([w[:, PM[:, k] == p].sum(1) for p in range(P)], 1) for k in range(4)], 1).reshape(4 * G, P)
def lda(X, W, lam, rank=4):
    """class means and shared covariance from soft labels -> linear + quadratic-free log-likelihood function"""
    n = W.sum(0); mu = (W.T @ X) / n[:, None]; mu = mu - (n[:, None] * mu).sum(0) / n.sum(); C = (X.T @ X - (mu.T * n) @ mu) / n.sum(); C = C.cpu().double(); C = C + lam * torch.eye(len(C), dtype=torch.double) * C.diagonal().mean(); B = torch.linalg.solve(C, mu.T.cpu().double()).float().to(dev); return lambda Z: Z @ B - .5 * (mu * B.T).sum(1)
if __name__ == '__main__':
    for q in sys.argv[1:]:
        t0 = time.time(); m, j = q.split('_')[0], int(q.split('_')[1]); use = [k for k in (1, 2, 3, 4) if k != j]; X = feats(m, j, 0 if j < 5 else 3)[0]; Y = lambda k: (lambda y: y / y.sum(1, keepdim=True))(torch.as_tensor(J['post'][names.index(f'{m}_{k}')]).reshape(-1, P).to(dev)); t = Y(j) if j < 5 else None
        w = fit(torch.cat([feats(m, k, 0)[0] for k in use]), torch.cat([Y(k) for k in use]), .1); L0 = torch.log_softmax((X @ w[:-1] + w[-1]) * .7, 1); fold = torch.as_tensor(np.random.default_rng(3).permutation(G) % 6, device=dev).repeat_interleave(4)
        nats = lambda L: '' if t is None else f'{float((t * torch.log(post(L).clamp_min(1e-6))).sum(1).mean()) + np.log(P):.3f}'; clear = lambda L: float(post(L).amax(1).mean())
        for lam in (.3, 1.):
            L = L0; o = [f'start {nats(L)} (certainty {clear(L):.2f})']; W = post(L)
            for it in range(40):
                N = torch.zeros_like(L)
                for k in range(6): N[fold == k] = lda(X[fold != k], W[fold != k], lam)(X[fold == k])
                L = torch.log_softmax(N * .8, 1); W = post(L)
                if it in (0, 1, 3, 7, 15, 25, 39): o.append(f'{it + 1}: {nats(L)} ({clear(L):.2f})')
            print(q, 'shrink', lam, '|', ' '.join(o), f'| {time.time()-t0:.0f}s', flush=True)
            if lam == 1.: np.savez(OUT / f'dem_{q}.npz', ll=L.cpu().numpy(), ll0=L0.cpu().numpy())
