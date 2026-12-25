# How many nats does "end of trial" carry about "the next 40 ms"? Calibrated within trials (true adjacency known).
import sys
import numpy as np
m, s = sys.argv[1], sys.argv[2]; G = 2748
z = np.load(f'train_{m}_{s}.npz'); o = np.argsort(z['y'], kind='stable'); C = z['C'][o]; U = C.shape[1]
def feat(a, b):  # residual (glyph mean removed) variance-stabilised counts in 5 ms bins a..b
    x = np.sqrt(C[..., a:b].sum(-1, dtype=np.float32) + .375).reshape(G, 4, U)
    x = (x - x.mean(1, keepdims=True)) * np.sqrt(4 / 3)
    x = x.reshape(-1, U); return x / (x.std(0) + 1e-3)
rng = np.random.default_rng(0); f = np.repeat(rng.integers(0, 2, G), 4)  # split by glyph
out = []
for name, xs, y in (('gap 0ms', [(22, 32), (32, 42)], (42, 50)), ('gap 100ms', [(2, 12), (12, 22)], (42, 50))):
    X = np.hstack([feat(*w) for w in xs]); Y = feat(*y); tr, te = f == 0, f == 1
    W = np.linalg.solve(X[tr].T @ X[tr] + 2000 * np.eye(X.shape[1]), X[tr].T @ Y[tr])
    R = Y[tr] - X[tr] @ W; n = tr.sum()
    S1 = .9 * R.T @ R / n + .1 * np.eye(U) * (R ** 2).mean(); S0 = .9 * Y[tr].T @ Y[tr] / n + .1 * np.eye(U) * (Y[tr] ** 2).mean()
    A1, A0 = np.linalg.inv(S1), np.linalg.inv(S0); c = .5 * (np.linalg.slogdet(S0)[1] - np.linalg.slogdet(S1)[1])
    P, Q = X[te] @ W, Y[te]
    # LLR(i,j) = log N(y_j | Wx_i,S1) - log N(y_j|0,S0)
    qa = Q @ A1; L = c - .5 * (np.einsum('ij,ij->i', qa, Q)[None] - 2 * P @ qa.T + np.einsum('ij,jk,ik->i', P, A1, P)[:, None]) + .5 * np.einsum('ij,jk,ik->i', Q, A0, Q)[None]
    d = np.diag(L); rank = (L > d[:, None]).mean(1)
    out.append(f'{name}: true-pair LLR {d.mean():.2f} nats | wrong-pair {L.mean():.2f} | median rank {np.median(rank)*100:.1f}% | top1 {np.mean(rank==0)*100:.2f}% of {len(d)}')
print(m, 's' + s, ' || '.join(out))
