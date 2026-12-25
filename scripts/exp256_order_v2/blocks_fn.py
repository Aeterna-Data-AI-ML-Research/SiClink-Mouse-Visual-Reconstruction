import numpy as np, torch; from nce import dev
def auc(s, y):
    r = torch.empty_like(s)
    r[s.argsort()] = torch.arange(1, len(s) + 1, device=s.device, dtype=s.dtype)
    a, b = float(y.sum()), float((~y).sum())
    return (float(r[y].sum()) - a * (a + 1) / 2) / (a * b)


def cv(X, y, lam=300., seed=0):
    X = (X - X.mean(0)) / X.std(0).clamp_min(1e-3)
    f = torch.as_tensor(np.random.default_rng(seed).integers(0, 5, len(X)), device=dev)
    t = y.float() - y.float().mean()
    s = torch.zeros(len(X), device=dev)
    I = lam * torch.eye(X.shape[1], device=dev)
    for k in range(5):
        a = f != k
        w = torch.linalg.solve((X[a].T @ X[a] + I).cpu(), (X[a].T @ t[a]).cpu()).to(dev)
        s[~a] = X[~a] @ w
    return auc(s, y)


