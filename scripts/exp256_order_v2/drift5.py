"""EXP256: label-free drift of every session incl. the Task 2 session: group-structure direction (prior5) + drift transferred from the other labelled sessions; time arrow of session 5 from the transfer.
Saves drift5_{rec}.npy = log pass probabilities [group, 4, 5] (groups in character order for sessions 1-4, file order for session 5)"""
import numpy as np, torch
from nce import Rec, OUT, dev; from slow import counts; from drift2_fn import direction; from prior5 import fit1d; from dtrans import feats, fit, J, names, G, P
def icc(y): y = (y - y.mean()) / y.std(); s = y.sum(1); return float((s**2 - (y**2).sum(1)).mean() / 12)
def unsup(m, j):
    r = Rec(m, j); kind, lab = np.asarray(r.kind), np.asarray(r.label); i = np.where(kind == (0 if j < 5 else 3))[0]; o = torch.as_tensor(i[np.argsort(lab[i], kind='stable')]); best = None; f = np.random.default_rng(0).permutation(G) % 8
    for nm in ('whole', 'halves'):
        X = (counts(r, 0, 250) if nm == 'whole' else torch.cat([counts(r, 0, 125), counts(r, 125, 250)], 1)).cpu().double()[o]; X = (X - X.mean(0)) / X.std(0).clamp_min(1e-3); D = X.reshape(G, 4, -1)
        for lam in (.02, .3, 1., 3., 10.):
            w, _ = direction(D, lam); y = np.zeros((G, 4))
            for k in range(8): a = torch.as_tensor(f != k); q, _ = direction(D[a], lam); q = q / float((X @ q).std()); q = q * torch.sign((X @ q) @ (X @ w)); y[f == k] = (D[~a] @ q).numpy()
            c = icc(y); best = (c, nm, lam, y) if best is None or c < best[0] else best
    c, nm, lam, y = best; mu, sd, R = fit1d(y); return c, -.5 * ((y[..., None] - mu) / sd)**2
ls = lambda L: L - np.log(np.exp(L - L.max(-1, keepdims=True)).sum(-1, keepdims=True)) - L.max(-1, keepdims=True); res = {}
for m in ('mice1', 'mice2'):
    F = {j: feats(m, j, 0 if j < 5 else 3)[0] for j in (1, 2, 3, 4, 5)}; Y = {j: torch.as_tensor(J['post'][names.index(f'{m}_{j}')]).reshape(-1, P).to(dev) for j in (1, 2, 3, 4)}; Y = {j: y / y.sum(1, keepdim=True) for j, y in Y.items()}
    for j in (1, 2, 3, 4, 5):
        use = [k for k in (1, 2, 3, 4) if k != j]; w = fit(torch.cat([F[k] for k in use]), torch.cat([Y[k] for k in use]), .1); A = ls((F[j] @ w[:-1] + w[-1]).cpu().numpy().reshape(G, 4, P)); c, B = unsup(m, j); B = ls(B); q = lambda L: np.exp(L) @ np.arange(5); rr = np.corrcoef((q(A) - q(A).mean(1, keepdims=True)).ravel(), (q(B) - q(B).mean(1, keepdims=True)).ravel())[0, 1]
        if rr < 0: B = B[..., ::-1]
        res[m, j] = (A, B); txt = ''
        if j < 5: y = Y[j].cpu().numpy().reshape(G, 4, P); n = lambda L: (y * ls(L)).sum(2).mean() + np.log(5); txt = f'transfer {n(.7 * A):.3f}, unsupervised {n(B):.3f} | sums ' + ' '.join(f'{a}/{b}:{n(a * A + b * B):.3f}' for a in (.3, .5, .7) for b in (.3, .5, .7))
        print(m, j, f'repeat correlation {c:+.3f}, agreement of the two estimates r={rr:+.2f} |', txt, flush=True); np.save(OUT / f'drift5_{m}_{j}.npy', ls(.7 * A + .7 * B).astype('f4'))
