"""EXP262: is the noise of an average of 5 repeats really (variance between repeats) / 5? If every pass shows each character once, slow drift adds to the spread between the repeats but is the same for all averages: then the noise of the averages is smaller,
and errfix.py takes away too much noise from the measured rest, leaves too small a model error, and its test at 20 trials is too kind to a sharp belief.
In directions with little signal the variance of the averages must be (between repeats) / 5 if the repeats are independent; a ratio clearly below 1 shows drift. Directions are found on half of the characters and judged on the other half.
Training recordings of session 6 only.      usage: noise5.py mouse"""
import sys
import numpy as np
from pathlib import Path
T = Path('/tmp/siclink260'); m = sys.argv[1]
f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz')
tr = f['tr'].astype('f8'); N, K, n = tr.shape; rng = np.random.default_rng(0)
print(f'{m}: {N} characters x {K} repeats x {n}; order of the columns: mean response of each', (tr.mean((0, 2)) / tr.mean()).round(4))
half = rng.permutation(N); A, B = half[:N // 2], half[N // 2:]
w = lambda x: (lambda r: r.T @ r / (len(x) * (K - 1)))((x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1]))
v = lambda x: np.cov(x.mean(1).T)
res = []
for a, b in ((A, B), (B, A)):
    Wa, Va = w(tr[a]) + 1e-6 * np.eye(n), v(tr[a])
    # strongest directions of the spread between repeats, and those where the averages vary least for that spread
    l, U = np.linalg.eigh(Wa); U = U[:, ::-1]
    Wb, Vb = w(tr[b]), v(tr[b])
    r1 = np.array([(U[:, j] @ Vb @ U[:, j]) / (U[:, j] @ Wb @ U[:, j] / K) for j in range(40)])
    top = U[:, :60]; L = np.linalg.cholesky(np.linalg.inv(top.T @ Wa @ top)); q, Q = np.linalg.eigh(L.T @ (top.T @ Va @ top) @ L * K); D = top @ L @ Q
    r2 = np.array([(D[:, j] @ Vb @ D[:, j]) / (D[:, j] @ Wb @ D[:, j] / K) for j in range(12)])
    res.append((l[::-1][:10] / l.sum(), r1, r2))
print('   share of the spread between repeats in its first directions', np.mean([r[0] for r in res], 0).round(3))
print('   variance of the averages / (between repeats / 5) there (1 = independent, below 1 = drift)', np.mean([r[1] for r in res], 0)[:20].round(2))
print('   lowest ratios among the 60 strongest directions, judged on the other half', np.mean([r[2] for r in res], 0).round(2))
# a slow direction makes the repeats of a character avoid each other: kurtosis-like check, the five values of a character spread more evenly than independent draws from the same pool
l, U = np.linalg.eigh(w(tr)); u = U[:, -8:][:, ::-1]
z = tr @ u; z = z - z.mean((0, 1))
for j in range(8):
    x = z[:, :, j]; ms_w = ((x - x.mean(1, keepdims=True))**2).sum() / (N * (K - 1)); ms_b = K * x.mean(1).var(ddof=1)
    s = np.array([K * rng.permuted(x.ravel()).reshape(N, K).mean(1).var(ddof=1) for _ in range(20)])
    print(f'   direction {j}: between characters x 5 {ms_b:.4f}, between repeats {ms_w:.4f}, ratio {ms_b / ms_w:.3f} (shuffled over all trials {s.mean() / x.var():.3f} +- {s.std() / x.var():.3f})')
