"""EXP256: assign every training trial to one of five passes. usage: passem.py mouse session [K]
Gaussian classes with a shared covariance on whole-trial activity; the four trials of a character must be in four different passes (EM over the 120 ways).
Fitted on half of the characters. Honest check on the others, each trial judged ALONE: how often do two trials of one character land in the same pass?
Chance is about 0.20, a perfect assignment gives 0."""
import sys, itertools, numpy as np, torch
from nce import Rec, OUT, dev; from slow import counts
torch.set_num_threads(2)
m, j = sys.argv[1], int(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 else 5
r = Rec(m, j); kind, lab = np.asarray(r.kind), np.asarray(r.label); X = counts(r, 0, 250).cpu().double(); torch.set_default_dtype(torch.double); X = (X - X.mean(0)) / X.std(0).clamp_min(1e-3); U = X.shape[1]
i = np.where(kind == 0)[0]; o = torch.as_tensor(i[np.argsort(lab[i], kind='stable')]); D = X[o].reshape(-1, 4, U); D = D - D.mean((0, 1)); G = len(D); pm = torch.as_tensor(list(itertools.permutations(range(K), 4)))
def fit(a, it=80, seed=0):
    Da = D[a]; n = 4; s = Da.sum(1); A = torch.einsum('gku,gkv->uv', Da, Da); B = (s.T @ s - A) / (len(Da) * 12); C = A / (len(Da) * 4) + .02 * torch.eye(U); e, v = torch.linalg.eigh(C); W = v @ torch.diag(e**-.5) @ v.T; ev, q = torch.linalg.eigh(W @ B @ W); d = Da @ (W @ q[:, 0]); d = d / d.std()
    c = torch.linspace(-1.3, 1.3, K); L = -.5 * ((d[..., None] - c) / .8)**2
    for t in range(it):
        S = sum(L[:, k][:, pm[:, k]] for k in range(4)); w = torch.softmax(S, 1); R = torch.zeros(len(Da), 4, K)
        for k in range(4): R[:, k].index_add_(1, pm[:, k], w)
        N = R.sum((0, 1)); M = torch.einsum('gkp,gku->pu', R, Da) / N[:, None]; Sg = A / (len(Da) * 4) - (M.T * (N / N.sum())) @ M + .02 * torch.eye(U); P = torch.linalg.inv(Sg); H = M @ P; b = -.5 * (H * M).sum(1); L = Da @ H.T + b
    return H, b, M, P
g = np.random.default_rng(0).permutation(G); a, b = torch.as_tensor(g[:G // 2]), torch.as_tensor(g[G // 2:]); post = torch.zeros(G, 4, K); H1, b1, M1, P1 = fit(a); H2, b2, M2, P2 = fit(b)
cc = (M1 @ P1 @ M2.T); cc = cc / (M1 @ P1 * M1).sum(1).sqrt()[:, None] / (M2 @ P1 * M2).sum(1).sqrt(); f = 1 if cc.diagonal().sum() > cc.flip(1).diagonal().sum() else -1
if f < 0: H2, b2, M2 = H2.flip(0), b2.flip(0), M2.flip(0)
La, Lb = D[b] @ H1.T + b1, D[a] @ H2.T + b2; post[b], post[a] = torch.softmax(La, 2), torch.softmax(Lb, 2)
top = post.argmax(2); share = post.mean((0, 1)); col = np.mean([float((top[:, x] == top[:, y]).double().mean()) for x, y in itertools.combinations(range(4), 2)]); ch = float((torch.bincount(top.reshape(-1), minlength=K) / top.numel()).pow(2).sum())
soft = np.mean([float((post[:, x] * post[:, y]).sum(1).mean()) for x, y in itertools.combinations(range(4), 2)]); sch = float((share**2).sum()); perm = np.random.default_rng(1).permutation(G); ctl = np.mean([float((top[:, x] == top[perm, y]).double().mean()) for x, y in itertools.combinations(range(4), 2)])
Lf = torch.zeros(G, 4, K); Lf[b], Lf[a] = La, Lb; S = sum(Lf[:, k][:, pm[:, k]] for k in range(4)); w = torch.softmax(S, 1); R = torch.zeros(G, 4, K)
for k in range(4): R[:, k].index_add_(1, pm[:, k], w)
dist = [(float(((M1[x] - M1[y]) @ P1 @ (M1[x] - M1[y])).clamp_min(0))**.5) for x, y in zip(range(K - 1), range(1, K))]
print(f'{m}_{j}: same pass twice {col:.3f} (chance {ch:.3f}, other characters {ctl:.3f}) | soft {soft:.4f} vs {sch:.4f} | mean top probability alone {float(post.amax(2).mean()):.2f}, with the once-per-pass rule {float(R.amax(2).mean()):.2f} | distance between passes {np.round(dist, 2)} | shares {np.round(share.numpy(), 2)} | agreement of the two fits {np.round(cc.diagonal().numpy(), 2)}', flush=True)
np.savez(OUT / f'pass_{m}_{j}.npz', post=post.numpy(), R=R.numpy(), order=o.numpy(), H1=H1.numpy(), b1=b1.numpy(), M1=M1.numpy())
