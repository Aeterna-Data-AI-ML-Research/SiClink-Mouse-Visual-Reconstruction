"""EXP256: probability of each of the five passes for every training and Task 3 trial, from drift alone.
Direction cross-fitted by character (8 folds); time arrow from the side on which Task 1 lies; five ordered levels fitted in one dimension with the once-per-pass rule.
usage: prior5.py -> passprior_{rec}.npz with ll [character, repeat, pass], ll3 [Task 3 trial in file order, pass]"""
import itertools, numpy as np, torch
from nce import Rec, OUT; from slow import counts; from drift2_fn import direction
G = 2748; pm = np.array(list(itertools.permutations(range(5), 4)))
def fit1d(Y, it=300):  # Y [character, repeat]
    s = np.sort(Y, 1).mean(0); mu = np.interp(np.arange(5), np.linspace(0, 4, 4), s); sd = .7 * Y.std()
    for _ in range(it):
        L = -.5 * ((Y[..., None] - mu) / sd)**2; S = sum(L[:, k][:, pm[:, k]] for k in range(4)); w = np.exp(S - S.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); R = np.zeros((len(Y), 4, 5))
        for k in range(4):
            for p in range(5): R[:, k, p] = w[:, pm[:, k] == p].sum(1)
        mu = (R * Y[..., None]).sum((0, 1)) / R.sum((0, 1)); sd = ((R * (Y[..., None] - mu)**2).sum() / R.sum())**.5
    return mu, sd, R
if __name__ == '__main__':
    for m in ('mice1', 'mice2'):
        for j in range(1, 5):
            r = Rec(m, j); kind, lab = np.asarray(r.kind), np.asarray(r.label); z = np.load(OUT / f'drift2_{m}_{j}.npz'); X = (counts(r, 0, 250) if str(z['name']) == 'whole' else torch.cat([counts(r, 0, 125), counts(r, 125, 250)], 1)).cpu().double()
            i = np.where(kind == 0)[0]; o = torch.as_tensor(i[np.argsort(lab[i], kind='stable')]); o1, o3 = (torch.as_tensor(np.where(kind == k)[0]) for k in (1, 2)); X = (X - X[o].mean(0)) / X[o].std(0).clamp_min(1e-3); D = X[o].reshape(G, 4, -1); lam = float(z['lam']); w, _ = direction(D, lam); sd = float((X[o] @ w).std()); sg = float(np.sign((X[o1] @ w).mean())); w = w * sg / sd
            y = np.zeros((G, 4)); f = np.random.default_rng(0).permutation(G) % 8
            for k in range(8):
                a = torch.as_tensor(f != k); q, _ = direction(D[a], lam); q = q / float((X[o] @ q).std()); q = q * torch.sign((X[o] @ q) @ (X[o] @ w)); y[f == k] = (D[~a] @ q).numpy()
            mu, sd, R = fit1d(y); y3 = (X[o3] @ w).numpy(); ll = lambda y: -.5 * ((y[..., None] - mu) / sd)**2; p = np.exp(ll(y)); p /= p.sum(-1, keepdims=True)
            print(f'{m}_{j}: levels {np.round(mu, 2)} noise {sd:.2f} | Task 1 mean {float((X[o1] @ w).mean()):+.2f} | information about the pass: one trial {np.log(5) + (p * np.log(p)).sum(-1).mean():.2f} nats of 1.61, top probability alone {p.max(-1).mean():.2f}, with the rule {R.max(-1).mean():.2f}', flush=True)
            np.savez(OUT / f'passprior_{m}_{j}.npz', ll=ll(y).astype('f4'), ll3=ll(y3).astype('f4'), y=y, y3=y3, y1=(X[o1] @ w).numpy())
