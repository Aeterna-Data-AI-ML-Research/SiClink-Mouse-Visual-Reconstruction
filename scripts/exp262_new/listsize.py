"""EXP262: how small must a list of candidates be that CONTAINS the true picture, to reach the leaders' Task 4 (about 46)? 343 check characters, really measured (5 trials of recording 6, their rest shrunk to the noise of 20 trials as in fullgpu.py), true picture against random pictures of the broad set.
P(right) for a list of N = average over characters of (1 - share of distractors that beat the truth)^(N-1); score = 100 P + s (1 - P), s = what the present drawing gets without the truth.     Training recordings only.      usage: listsize.py mouse"""
import sys
import numpy as np
from pathlib import Path
D = Path('/tmp/siclink262'); m = sys.argv[1]; b = dict(np.load(D / f'up_b/b_{m}.npz')); h = np.load(D / f'up_b/errhalf_{m}.npz'); rng = np.random.default_rng(0)
P = b['P']; ids = b['held'][h['judge']]; one = b['one'][h['judge']]; ink = np.load(D / 'diag/ink.npy')[:len(P)]; s = {'mice1': 36.8, 'mice2': 31.}[m]
for name, E in (('old error', h['Ea']), ('corrected error', h['Et'])):
    L = np.linalg.cholesky(np.linalg.inv((E + np.diag(h['noise2'] / 20)).astype('f8'))).astype('f4'); pt = P[ids].astype('f4'); q = (pt + (one - pt) * h['scale']) @ L; t = pt @ L; et = (q * t).sum(1) - .5 * (t**2).sum(1)
    n, bad = 0, np.zeros(len(ids))
    for a in range(0, len(P), 40000): W = P[a:a + 40000].astype('f4') @ L; e = q @ W.T - .5 * (W**2).sum(1); e[np.arange(len(ids))[:, None] * 0 + ids[:, None] == np.arange(a, a + len(W))[None]] = -1e9; bad += (e > et[:, None]).sum(1); n += len(W)
    f = bad / n; print(f'{m} {name}: distractors of {n} that beat the truth: median {np.median(bad):.0f}, 25% {np.quantile(bad, .25):.0f}, 75% {np.quantile(bad, .75):.0f}'); print('   list of   ' + ' '.join(f'{N:>7d}' for N in (300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000)))
    p = [np.mean((1 - f)**(N - 1)) for N in (300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000)]; print('   right     ' + ' '.join(f'{100 * v:6.0f}%' for v in p)); print('   score     ' + ' '.join(f'{100 * v + s * (1 - v):7.1f}' for v in p), flush=True)
