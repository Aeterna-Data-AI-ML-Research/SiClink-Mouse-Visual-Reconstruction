"""EXP256: score every trial pair (end of i -> start of j) in each session, pool to character pairs, compare independent sessions.

Each session is normalised so that every trial has one successor and one predecessor. Controls: reversed links and shuffled characters.
"""
import sys, time; import numpy as np, torch
from nce import Rec, Net, feat, z_, CA, CB, OUT, dev
G = 2748


def towers(m, j, net=None):
    r = Rec(m, j)
    if net is None: net = Net(r.U).to(dev); net.load_state_dict(torch.load(OUT / f'nce_{m}.pt', map_location=dev)); net.eval()
    with torch.no_grad():
        ii = torch.arange(r.n, device=dev).split(2054); a = z_(torch.cat([feat(r, i, 250., 'A', CA, 150.) for i in ii])); b = z_(torch.cat([feat(r, i, 0., 'B', CB, 40.) for i in ii]))
        return r, net.k.exp() * torch.cat([net.A(x)[0] for x in a.split(2054)]), torch.cat([net.B(x)[0] for x in b.split(2054)])


def sink(a, b, T=1., n=8, C=2054):
    """row and column offsets that make exp(T a.b + u + v) doubly stochastic; the diagonal is excluded"""
    N = len(a); v = torch.zeros(N, device=dev)
    for _ in range(n):
        u, acc = [], torch.full((N,), -torch.inf, device=dev)
        for k in range(0, N, C):
            L = T * a[k:k + C] @ b.T; L[torch.arange(len(L)), torch.arange(k, k + len(L))] = -1e4; w = -torch.logsumexp(L + v, 1); u.append(w); acc = torch.logaddexp(acc, torch.logsumexp(L + w[:, None], 0))
        v = -acc
    return torch.cat(u), v


def pool(r, a, b, T=1., C=2054):
    """mean link probability between characters, times the number of trials (1 = chance), training trials only"""
    u, v = sink(a, b, T); o = np.flatnonzero(r.kind == 0); o = o[np.argsort(r.label[o], kind='stable')]; o = torch.as_tensor(o, device=dev); H = []
    for k in o.split(4 * 229):
        L = T * a[k] @ b[o].T + u[k][:, None] + v[o]; L[k[:, None] == o[None]] = -1e4; H.append(L.exp().reshape(len(k) // 4, 4, G, 4).mean((1, 3)))
    return torch.cat(H) * r.n


if __name__ == '__main__':
    M, t0 = [], time.time(); T = float(sys.argv[1]) if len(sys.argv) > 1 else 1.
    for m in ('mice1', 'mice2'):
        for j in range(1, 5):
            r, a, b = towers(m, j); H = pool(r, a, b, T); L = torch.log(.5 + .5 * H); L.fill_diagonal_(0); M.append(L.cpu().numpy()); print(m, j, f'{time.time()-t0:.0f}s', 'max', round(float(H.max()), 1), flush=True)
    M = np.stack(M); np.save(OUT / 'pair_scores.npy', M.astype('f2')); Z = M - M.mean(1, keepdims=True) - M.mean(2, keepdims=True) + M.mean((1, 2), keepdims=True); f = Z.reshape(8, -1); f = f / np.linalg.norm(f, axis=1, keepdims=True)
    c = f @ f.T; cr = f @ Z.transpose(0, 2, 1).reshape(8, -1).T / np.linalg.norm(Z.reshape(8, -1), axis=1); same = np.zeros((8, 8), bool); same[:4, :4] = same[4:, 4:] = 1; off = ~np.eye(8, dtype=bool)
    for nm, q in (('forward', c), ('reversed', cr)): print(nm, 'agreement r between sessions: same mouse', q[same & off].mean().round(4), 'other mouse', q[~same].mean().round(4))
    S = M.sum(0); g = np.random.default_rng(0); C0 = sum(x[p][:, p] for x, p in ((M[k], g.permutation(G)) for k in range(8)))
    for nm, q in (('real', S), ('shuffled characters', C0)):
        s = np.sort(q, 1)[:, ::-1]; print(f'{nm:20s} summed score: best {np.percentile(s[:,0],[10,50,90]).round(2)} 4th best {np.median(s[:,3]).round(2)} 10th {np.median(s[:,9]).round(2)} | pairs above 4/6/8/10:', [(q > x).sum() for x in (4, 6, 8, 10)])
