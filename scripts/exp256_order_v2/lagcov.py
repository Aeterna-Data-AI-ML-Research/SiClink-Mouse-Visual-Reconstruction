"""EXP256: how long does trial activity stay similar along the recovered order? usage: lagcov.py joint_save mouse session
Whole-trial activity with the character response removed. Canonical directions for lag 1, 2, 4.. are fitted on one half of the characters and tested on the other half."""
import sys, numpy as np, torch
from nce import OUT, Rec, dev; from slow import counts; from evoked import remove, mouse_tokens; from passchain import G, P
save, m, js = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')]; J = np.load(OUT / f'joint_{save}.npz'); R, T = mouse_tokens(m); rem = remove([counts(r, 0, 250) for r in R], T, m); nx = np.where(J['p'] > .8, J['j'], -1); half = np.random.default_rng(3).random(G) < .5
for j in js:
    r = R[j - 1]; X = rem[j - 1].cpu().double(); kind, lab = np.asarray(r.kind), np.asarray(r.label); i = np.where(kind == 0)[0]; tr = i[np.argsort(lab[i], kind='stable')]; post = J['post'][list(J['names']).index(f'{m}_{j}')].copy()
    post[np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)], 3] = 0; k, f = post.argmax(1), post.max(1); at = np.where(f > .8, tr[4 * np.arange(G)[:, None] + k], -1).T  # [pass, character] -> trial
    X = (X - X.mean(0)) / X.std(0); C = (X.T @ X / len(X)); e, v = torch.linalg.eigh(C + .1 * torch.eye(len(C), dtype=torch.double)); W = v @ torch.diag(e**-.5) @ v.T; Y = X @ W; out = []
    cur = np.tile(np.arange(G), (P, 1)); L = 0
    for lag in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        while L < lag: cur = np.where(cur >= 0, np.take_along_axis(nx, np.maximum(cur, 0), 1), -1); L += 1
        a = at; b = np.where(cur >= 0, np.take_along_axis(at, np.maximum(cur, 0), 1), -1); ok = (a >= 0) & (b >= 0); h = np.tile(half, (P, 1)); A, B = a[ok], b[ok]; h = h[ok]; f1 = Y[A[h]].T @ Y[B[h]] / h.sum(); u, s, vt = torch.linalg.svd(f1); p, q = Y[A[~h]] @ u[:, :6], Y[B[~h]] @ vt[:6].T; rho = ((p - p.mean(0)) * (q - q.mean(0))).mean(0) / p.std(0) / q.std(0); out.append(f'{lag}: {np.round(rho.numpy(), 2)} (n {(~h).sum()})')
    print(m, j, 'correlation of the six best directions, unseen characters, by lag\n   ', '\n    '.join(out), flush=True)
