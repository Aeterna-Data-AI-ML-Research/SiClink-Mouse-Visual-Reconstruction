import time, numpy as np, torch
from vec5 import compress, compress_exact
torch.manual_seed(0); a = torch.randn(4000, 900) * torch.exp(-torch.arange(900) / 120.); b = torch.randn(4000, 900)
t = time.time(); x, y, k = compress(a, b); print('fast', round(time.time() - t, 1), k); t = time.time(); u, v, q = compress_exact(a, b); print('exact', round(time.time() - t, 1), q)
M = a @ b.T; print('error against the full product: fast', float((x @ y.T - M).norm() / M.norm()), 'exact', float((u @ v.T - M).norm() / M.norm()))
