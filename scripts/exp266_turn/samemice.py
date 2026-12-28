"""EXP266: did the two mice see the SAME new shapes in Task 4 (in different order)? Tested with the data instead of taken from the host's page.
A linear map from mouse 1's mean response to mouse 2's is fitted on training characters (both mice saw the same 2,748). Calibration on characters left out of the fit, 5 repeats each:
'same' = mouse 2 holds the same 300 characters (the partner is there), 'different' = mouse 2 holds 300 other characters. Then the 300 new shapes of mouse 1 against the 300 of mouse 2
(20 repeats, and 5 of the 20). Printed per case: how far the best match of a row stands out (z of the row maximum, gap to the second), and how often mouse 1 -> 2 and mouse 2 -> 1 name each other.
A DIAGNOSIS on this computer.      usage: samemice.py"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
rng = np.random.default_rng(3)
D = {m: data(m, 6, '_famb', 300, .5, None, 'oofu') for m in ('mice1', 'mice2')}
X = {m: D[m]['one'] / D[m]['noise'] for m in D}; Qm = {m: D[m]['Q'] / D[m]['noise'] for m in D}; mu = {m: X[m].mean((0, 1)) for m in D}


def trials(m):                                                              # single test trials in the same space as Q
    f, e = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz'); W = e['W']; P0 = e['pred'].astype('f4') @ W; c = P0[:2748].mean(0)
    ev, V = np.linalg.eigh(np.cov((P0[::3] - c).T)); V = np.ascontiguousarray(V[:, ::-1][:, :300]); te = (f['te'].astype('f4') @ W - c) @ V
    print(f'   {m}: test trials {te.shape}, their mean equals Q: {np.abs(te.mean(1) - D[m]["Q"]).max():.4f}'); return te / D[m]['noise']


def fit(tr, lam):
    a, b = X['mice1'][tr].mean(1) - mu['mice1'], X['mice2'][tr].mean(1) - mu['mice2']
    return np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ b), np.linalg.solve(b.T @ b + lam * np.eye(b.shape[1]), b.T @ a)


def sim(a, b, B):                                                           # a: mouse 1 rows, b: mouse 2 rows, both centred; correlation of the mapped a with b
    z = a @ B; z = z - z.mean(0); b = b - b.mean(0); z /= np.linalg.norm(z, axis=1, keepdims=True); b = b / np.linalg.norm(b, axis=1, keepdims=True); return z @ b.T


def stats(name, a1, a2, B12, B21, truth=None):
    S = (sim(a1, a2, B12) + sim(a2, a1, B21).T) / 2; so = np.sort(S, 1); z = (so[:, -1] - S.mean(1)) / S.std(1); gap = (so[:, -1] - so[:, -2]) / S.std(1)
    r, c = S.argmax(1), S.argmax(0); mutual = np.mean(c[r] == np.arange(len(S)))
    t = '' if truth is None else f' | true partner first {np.mean(r == truth):.2f}'
    print(f'   {name:58s} z of the best match: median {np.median(z):.2f}, 90% {np.quantile(z, .9):.2f} | gap to the second: median {np.median(gap):.2f}, 90% {np.quantile(gap, .9):.2f} | name each other {mutual:.2f}{t}', flush=True)
    return S


te = {m: trials(m) for m in D}
for lam in (30., 300.):
    print(f'ridge {lam:g}')
    for s in range(3):
        p = rng.permutation(2748); A, Bc, tr = p[:300], p[300:600], p[600:]; B12, B21 = fit(tr, lam)
        c1 = lambda i, k: X['mice1'][i][:, k].mean(1) - mu['mice1']; c2 = lambda i, k: X['mice2'][i][:, k].mean(1) - mu['mice2']; k5 = np.arange(5)
        stats(f'training, SAME 300 characters, 5 repeats ({s})', c1(A, k5), c2(A, k5), B12, B21, np.arange(300))
        stats(f'training, DIFFERENT characters, 5 repeats ({s})', c1(A, k5), c2(Bc, k5), B12, B21)
        # half the partners present: 150 shared + 150 others each
        Hm = np.r_[A[:150], Bc[:150]]; stats(f'training, HALF shared, 5 repeats ({s})', c1(A, k5), c2(Hm, k5), B12, B21)
    B12, B21 = fit(np.arange(2748), lam)
    S = stats('NEW SHAPES, 20 repeats', Qm['mice1'] - mu['mice1'], Qm['mice2'] - mu['mice2'], B12, B21)
    for s in range(2):
        k1, k2 = rng.permutation(20)[:5], rng.permutation(20)[:5]; stats(f'NEW SHAPES, 5 of the 20 repeats ({s})', te['mice1'][:, k1].mean(1) - mu['mice1'], te['mice2'][:, k2].mean(1) - mu['mice2'], B12, B21)
    # same order? correlation of shape i of mouse 1 with shape i of mouse 2 against other pairs
    print(f'   new shapes: mean similarity of the pairs with the same number {np.diag(S).mean():+.4f}, of all pairs {S.mean():+.4f} (sd of a pair {S.std():.3f})')
    np.save(f'/tmp/siclink262/samemice_S_{int(lam)}.npy', S)
