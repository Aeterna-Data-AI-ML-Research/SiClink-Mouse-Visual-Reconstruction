# Glyph->next-glyph link score from one recording: continuity LLR(end of trial i, start of trial j), pooled over the 4x4 repeats.
import sys
import numpy as np
m, s = sys.argv[1], sys.argv[2]; G = 2748
z = np.load(f'train_{m}_{s}.npz'); o = np.argsort(z['y'], kind='stable'); C = z['C'][o]; U = C.shape[1]; N = 4 * G
def feat(a, b):
    x = np.sqrt(C[..., a:b].sum(-1, dtype=np.float32) + .375); return (x - x.mean(0)) / (x.std(0) + 1e-3)
# fit within trials: 110-210 ms -> 210-250 ms; apply across trials: 150-250 ms -> next trial 0-40 ms
X = np.hstack([feat(22, 32), feat(32, 42)]); Y = feat(42, 50)
W = np.linalg.solve(X.T @ X + 2000 * np.eye(2 * U, dtype=np.float32), X.T @ Y)
R = Y - X @ W; S1 = .9 * R.T @ R / N + .1 * np.eye(U) * (R ** 2).mean(); A = np.linalg.inv(S1).astype(np.float32)
P = np.hstack([feat(30, 40), feat(40, 50)]) @ W; Q = feat(0, 8); P -= P.mean(0)
PA = P @ A; row = -.5 * (PA * P).sum(1)
# column term: empirical marginal of start states under all candidate predecessors (keeps the score a likelihood ratio)
Sg = np.empty((G, G), np.float32)
L = np.empty((N, N), np.float32)
np.matmul(PA, Q.T, out=L); L += row[:, None]
T = .5; L *= T                                    # tempered: within-trial fit is over-confident across trials
mx = L.max(0); L -= mx; np.exp(L, out=L)
L /= L.mean(0)                                    # p(j | i) / p(j): normalise over predecessors
Sg = L.reshape(G, 4, G, 4).mean((1, 3)); Sg = np.log(Sg + 1e-6)
np.save(f'S_{m}_{s}.npy', Sg.astype(np.float32))
print(m, s, 'done')
