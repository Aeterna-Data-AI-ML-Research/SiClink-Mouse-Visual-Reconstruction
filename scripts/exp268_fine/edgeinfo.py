"""EXP268: how much do the two sides of the edge between neighbouring trials hold about each other, by time scale? Known trials with sure passes, true order from the chains.
For bin width w and K bins on each side: vector a = rest of the last K bins of trial k (per unit: count - the unit's usual count in that bin for that recording), b = first K bins of trial k+1.
Gaussian information between a and b (canonical correlations, ridge, fitted on 3/4 of the pairs and judged on 1/4 as log likelihood ratio in bits) for true neighbours;
the same for pairs two places apart (k, k+2: the slow state without the edge) shows what the edge itself adds. Population version: the sum over units only.
usage: edgeinfo.py mouse rec"""
import sys, time
import numpy as np
sys.path.insert(0, '../exp256_order_v2')
from nce import OUT
from passchain import G
from clues6 import CH
D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'; m, J = sys.argv[1], int(sys.argv[2]); nu = {'mice1': 134, 'mice2': 78}[m]; t0 = time.time()
d = np.load(D + f'train/{m}/session{J}.npz'); tp, u, s, tg = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'), d['target']; nt = len(tp) - 1; tr = np.repeat(np.arange(nt), np.diff(tp))
o = np.argsort(tg, kind='stable').reshape(G, 4); post = np.load(OUT / f'passes_t3_{m}.npz')[f'post{J}']; ps, sure = post.argmax(2), post.max(2) > .95
at = -np.ones((5, G), int); c, r = np.nonzero(sure); at[ps[c, r], c] = o[c, r]                                  # trial at (pass, character)
seq = [at[p, ch] for p, ch in CH if len(ch) > 30]; print(f'{m} rec {J}: {nt} trials, {sum(map(len, seq))} places in long chains, known {sum((q >= 0).sum() for q in seq)}, spikes per trial {len(s) / nt:.0f} | units by rate (Hz), highest: {np.round(np.sort(np.bincount(u, minlength=nu) / nt * 4)[::-1][:12])}', flush=True)


def pairs(gap):
    A, B = [], []
    for q in seq:
        k = (q[:-gap] >= 0) & (q[gap:] >= 0); A.append(q[:-gap][k]); B.append(q[gap:][k])
    return np.concatenate(A), np.concatenate(B)


def info(a, b, lam=30.):
    n = len(a); h = np.arange(n) % 4 == 0; a = a - a[~h].mean(0); b = b - b[~h].mean(0); Caa = a[~h].T @ a[~h] / (~h).sum() + lam / (~h).sum() * np.eye(a.shape[1]); Cbb = b[~h].T @ b[~h] / (~h).sum() + lam / (~h).sum() * np.eye(b.shape[1]); Cab = a[~h].T @ b[~h] / (~h).sum()
    W = np.linalg.solve(Caa, Cab); R = Cbb - Cab.T @ W; Ri, Bi = np.linalg.inv(R), np.linalg.inv(Cbb); e = b[h] - a[h] @ W
    ll = -.5 * np.einsum('ni,ij,nj->n', e, Ri, e) - .5 * np.linalg.slogdet(R)[1] + .5 * np.einsum('ni,ij,nj->n', b[h], Bi, b[h]) + .5 * np.linalg.slogdet(Cbb)[1]; return ll.mean() / np.log(2), ll.std() / len(ll)**.5 / np.log(2)


for w_ms, K in ((2.5, 4), (5, 4), (10, 4), (25, 4), (50, 4), (125, 2)):
    w = int(w_ms * 30); nb = 7500 // w; X = np.zeros((nt, nu, nb), 'f4'); np.add.at(X, (tr, u, np.minimum(s // w, nb - 1)), 1); X = np.sqrt(X); X -= X.mean(0)
    out = []
    for gap in (1, 2):
        ia, ib = pairs(gap); a, b = X[ia][:, :, -K:], X[ib][:, :, :K]
        pop = info(a.sum(1), b.sum(1), 1.); full = info(a.reshape(len(a), -1), b.reshape(len(b), -1), 300.) if nu * K <= 320 else (np.nan, np.nan)
        same = np.mean([np.corrcoef(a[:, i, -1], b[:, i, 0])[0, 1] for i in range(nu)]); out.append(f'{"neighbours" if gap == 1 else "two apart"}: summed over units {pop[0]:.2f} +- {pop[1]:.2f} bits, all units {full[0]:.2f} +- {full[1]:.2f}, same unit last bin with first bin r = {same:.3f}')
    print(f'bins {w_ms} ms x {K}: ' + ' | '.join(out) + f' | {time.time() - t0:.0f}s', flush=True)
