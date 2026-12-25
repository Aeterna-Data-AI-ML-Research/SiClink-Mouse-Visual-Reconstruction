"""EXP256: slow drift that separates passes. usage: drift.py mouse
Between-repeat covariance of whole-trial activity: a character's response makes it positive, passes (each character once per pass) make it negative.
Directions are fitted on half of the characters and tested on the others. Limit for 5 passes: -0.25 (training), 20 passes: -0.053 (Task 1)."""
import sys, numpy as np, torch
from nce import Rec, OUT, dev; from slow import counts
m = sys.argv[1]; g = np.random.default_rng(0)
def cov(D):  # D: [character, repeat, units] -> between-repeat and total covariance
    n = D.shape[1]; s = D.sum(1); a = torch.einsum('gku,gkv->uv', D, D); return ((s.T @ s - a) / (len(D) * n * (n - 1))).cpu().double(), (a / (len(D) * n)).cpu().double()
for j in range(1, 5):
    r = Rec(m, j); kind, lab = np.asarray(r.kind), np.asarray(r.label); X = counts(r, 0, 250); X = (X - X.mean(0)) / X.std(0).clamp_min(1e-3); s = ''
    for k, n in ((0, 4), (1, 20)):
        i = np.where(kind == k)[0]; o = torch.as_tensor(i[np.argsort(lab[i], kind='stable')], device=dev); D = X[o].reshape(-1, n, X.shape[1]); D = D - D.mean((0, 1)); p = g.permutation(len(D)); h = len(D) // 2; a, b = torch.as_tensor(p[:h], device=dev), torch.as_tensor(p[h:], device=dev)
        B, C = cov(D[a]); e, v = torch.linalg.eigh(C + .02 * torch.eye(len(C), dtype=torch.double)); W = v @ torch.diag(e**-.5) @ v.T; ev, q = torch.linalg.eigh(W @ B @ W); w = (W @ q[:, :5]).float().to(dev); Y = D[b] @ w; Y = Y / Y.reshape(-1, 5).std(0); ss = Y.sum(1); icc = ((ss**2 - (Y**2).sum(1)).mean(0) / (n * (n - 1))).cpu().numpy(); se = (2 / (len(b) * n * (n - 1)))**.5
        s += f" {'train' if k == 0 else 'T1'} most negative: fit {np.round(ev[:3].numpy(), 3)} unseen {np.round(icc, 3)} (s.e. {se:.4f}) |"
        if k == 0: np.savez(OUT / f'drift_{m}_{j}.npz', w=w.cpu().numpy(), d=(X @ w).cpu().numpy())
        y = Y[..., 0].reshape(-1); s += f' kurtosis {float((y**4).mean() / (y**2).mean()**2 - 3):.2f}'
    print(m, j, s, flush=True)
