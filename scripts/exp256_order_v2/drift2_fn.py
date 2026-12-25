import numpy as np, torch
def direction(D, lam):
    U = D.shape[2]; s = D.sum(1); A = torch.einsum('gku,gkv->uv', D, D); B = (s.T @ s - A) / (len(D) * 12); C = A / (len(D) * 4) + lam * torch.eye(U, dtype=torch.double); e, v = torch.linalg.eigh(C); W = v @ torch.diag(e**-.5) @ v.T; ev, q = torch.linalg.eigh(W @ B @ W); return W @ q[:, 0], ev[:3].numpy()
def _(): pass
