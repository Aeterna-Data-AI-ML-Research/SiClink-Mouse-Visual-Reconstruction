"""EXP256: better pass prediction from single trials, trained on the solver's pass assignments (soft), cross-fitted over 8 character folds.
usage: relearn.py joint_save out_tag hide_fraction   -> passprior{out}_{rec}.npz (same layout as prior5.py). Hidden repeats are never used for training."""
import sys, numpy as np, torch
from nce import Rec, OUT; from slow import counts; from evoked import mouse_tokens
torch.set_num_threads(6); save, out, frac = sys.argv[1], sys.argv[2], float(sys.argv[3]); G, P = 2748, 5; J = np.load(OUT / f'joint_{save}.npz'); fold = np.random.default_rng(5).permutation(G) % 8
def fit(X, Y, lam, it=60):  # soft-label multinomial regression
    n, d = X.shape; w = torch.zeros(d + 1, P, requires_grad=True); A = torch.cat([X, torch.ones(n, 1)], 1); opt = torch.optim.LBFGS([w], max_iter=it, history_size=10, line_search_fn='strong_wolfe')
    def f(): opt.zero_grad(); l = -(Y * torch.log_softmax(A @ w, 1)).sum(1).mean() + lam * (w[:-1]**2).sum(); l.backward(); return l
    opt.step(f); return w.detach()
for r, n in enumerate(J['names']):
    m, j = str(n).split('_'); R = Rec(m, int(j)); kind, lab = np.asarray(R.kind), np.asarray(R.label); i = np.where(kind == 0)[0]; o = torch.as_tensor(i[np.argsort(lab[i], kind='stable')]); o3 = torch.as_tensor(np.where(kind == 2)[0])
    X = torch.cat([counts(R, a, b) for a, b in ((0, 125), (125, 250))], 1).cpu(); X = (X - X[o].mean(0)) / X[o].std(0).clamp_min(1e-2); X3, X = X[o3], X[o]; Y = torch.as_tensor(J['post'][r]).reshape(-1, P).clone(); ok = np.ones((G, 4), bool)
    if frac: ok[np.random.default_rng(10 * int(m[-1]) + int(j)).permutation(G)[:int(frac * G)], 3] = False
    ok = ok.reshape(-1); Y = Y / Y.sum(1, keepdim=True); F = np.repeat(fold, 4); old = np.load(OUT / f'passprior_{n}.npz'); q0 = torch.log_softmax(torch.as_tensor(old['ll']).reshape(-1, P), 1); gain = lambda lp: float((Y[ok] * lp[ok]).sum(1).mean() + np.log(P)); res = {}
    for lam in (.003, .01, .03):
        L = torch.zeros(len(X), P); L3 = torch.zeros(len(X3), P)
        for k in range(8):
            a = torch.as_tensor((F != k) & ok); w = fit(X[a], Y[a], lam); b = torch.as_tensor(F == k); L[b] = X[b] @ w[:-1] + w[-1]; L3 += (X3 @ w[:-1] + w[-1]) / 8
        L = L - torch.log(Y[ok].mean(0)); L3 = L3 - torch.log(Y[ok].mean(0)); res[lam] = (gain(torch.log_softmax(L, 1)), L, L3)
    lam = max(res, key=lambda k: res[k][0]); g, L, L3 = res[lam]; print(f'{n}: information about the pass, unseen characters: old {gain(q0):.3f} -> new {g:.3f} nats ({dict((k, round(v[0], 3)) for k, v in res.items())}); label certainty {float(Y[ok].amax(1).mean()):.2f}', flush=True)
    np.savez(OUT / f'passprior{out}_{n}.npz', ll=torch.log_softmax(L, 1).reshape(G, 4, P).numpy(), ll3=torch.log_softmax(L3, 1).numpy())
