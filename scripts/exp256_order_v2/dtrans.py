"""EXP256: does the drift between passes look the same in every session? Train the pass classifier on other sessions, test on this one (nats about the pass; group mean removed)."""
import sys, numpy as np, torch
from nce import Rec, OUT, dev; from slow import counts
G, P = 2748, 5; J = np.load(OUT / 'joint_t1.npz'); names = [str(n) for n in J['names']]; D = {}
def feats(m, j, kind0):
    R = Rec(m, j); kind, lab = np.asarray(R.kind), np.asarray(R.label); i = np.where(kind == kind0)[0]; i = torch.as_tensor(i[np.argsort(lab[i], kind='stable')], device=dev); X = torch.cat([counts(R, a, b) for a, b in ((0, 125), (125, 250))], 1).to(dev)[i]; mu, sd = X.mean(0), X.std(0).clamp_min(.05); X = (X - mu) / sd
    X = X.reshape(G, 4, -1); return ((X - X.mean(1, keepdim=True)) * (4 / 3)**.5).reshape(4 * G, -1), mu, sd
def fit(X, Y, lam, it=80):
    X = X.cpu(); Y = Y.cpu(); w = torch.zeros(X.shape[1] + 1, P, requires_grad=True); A = torch.cat([X, torch.ones(len(X), 1)], 1); opt = torch.optim.LBFGS([w], max_iter=it, history_size=10, line_search_fn='strong_wolfe')
    def f(): opt.zero_grad(); l = -(Y * torch.log_softmax(A @ w, 1)).sum(1).mean() + lam * (w[:-1]**2).sum(); l.backward(); return l
    opt.step(f); return w.detach().to(dev)
if __name__ == '__main__':
    for m in ('mice1', 'mice2'):
        F = {j: feats(m, j, 0) for j in (1, 2, 3, 4)}; S5 = feats(m, 5, 3); Y = {j: torch.as_tensor(J['post'][names.index(f'{m}_{j}')]).reshape(-1, P).to(dev) for j in F}; Y = {j: y / y.sum(1, keepdim=True) for j, y in Y.items()}; nats = lambda L, y: float((y * torch.log_softmax(L, 1)).sum(1).mean()) + np.log(P)
        print(m, 'mean rate change between sessions (sd units), session 5 vs 4 and 4 vs 3', float(((S5[1] - F[4][1]) / F[4][2]).abs().median()), float(((F[3][1] - F[4][1]) / F[4][2]).abs().median()))
        W = {}
        for j in F:
            h = torch.arange(4 * G, device=dev) // 4 % 2 == 0; w = fit(F[j][0][h], Y[j][h], .01); own = nats(F[j][0][~h] @ w[:-1] + w[-1], Y[j][~h]); W[j] = fit(F[j][0], Y[j], .01); o = []
            for lam in (.01, .1):
                w = fit(torch.cat([F[k][0] for k in F if k != j]), torch.cat([Y[k] for k in F if k != j]), lam); L = F[j][0] @ w[:-1] + w[-1]; o.append(' '.join(f'{nats(L * s, Y[j]):.3f}' for s in (.25, .5, 1.)))
            print(m, j, f'same session {own:.3f} nats | other sessions (scale .25 .5 1)', o, '| single sessions at .5:', [round(nats((F[j][0] @ W[k][:-1] + W[k][-1]) * .5, Y[j]), 3) for k in W if k != j], flush=True)
