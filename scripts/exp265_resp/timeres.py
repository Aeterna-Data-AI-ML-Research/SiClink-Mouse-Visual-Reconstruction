"""EXP265: how much does the time resolution matter for naming the character of ONE trial? Training trials of one recording, templates = averages of the other repeats (one repeat left out in turn),
classifier = distance in the noise-whitened space (pooled noise of the template repeats, shrunk). Hard time bins from 0 to 250 ms.
Printed: named right among 2,748 and bits (log2 2748 + mean log2 probability of the true character, temperature fitted).     usage: timeres.py mouse recording [bins=1,5,12,25,50] [units=all]"""
import sys, time
from pathlib import Path
import numpy as np
t0 = time.time(); m, j = sys.argv[1], int(sys.argv[2]); arg = dict(a.split('=') for a in sys.argv[3:])
U = Path('/Volumes/pics/kaggle/SiClink/Untitled/data')
D = U / 'raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset' if j == 6 else U / 'official_dataset'
a = np.load(D / f'train/{m}/session{j}.npz'); tp, ss, ui, tg = a['trial_ptr'], a['spike_samples'], a['unit_index'], a['target']
N, nu = len(tg), int(ui.max()) + 1; tr = np.repeat(np.arange(N), np.diff(tp))
o = np.argsort(tg, kind='stable'); rank = np.empty(N, int); rank[o] = np.arange(N); K = N // 2748
print(f'{m} recording {j}: {N} trials, {K} repeats, {nu} units, {len(ss) / N:.0f} spikes per trial', flush=True)
def feats(nb):
    b = np.minimum(ss * nb // 7500, nb - 1)
    x = np.bincount((rank[tr] * nu + ui) * nb + b, minlength=N * nu * nb).reshape(2748, K, nu * nb).astype('f4')
    return np.sqrt(x + .375)
def run(x, alpha):
    n, K, Dm = x.shape; right, lp, cnt = 0, [], 0
    for k in range(K):
        oth = [i for i in range(K) if i != k]; tm = x[:, oth].mean(1); r = (x[:, oth] - tm[:, None]).reshape(-1, Dm)
        S = (r.T @ r / (n * (len(oth) - 1))).astype('f8'); l, E = np.linalg.eigh(S); l = l.clip(1e-9); Wh = (E / np.sqrt((1 - alpha) * l + alpha * l.mean())).astype('f4')
        a_, b_ = x[:, k] @ Wh, tm @ Wh
        d = (a_**2).sum(1)[:, None] + (b_**2).sum(1)[None] - 2 * a_ @ b_.T                # trial x character
        right += (d.argmin(1) == np.arange(n)).sum(); cnt += n
        lp.append(d)
    d = np.concatenate(lp); best = -9
    for T_ in (1, 1.5, 2, 3, 4, 6, 8, 12):                                     # temperature: the template noise makes the distances too sharp
        z = -d / (2 * T_); z = z - z.max(1, keepdims=True); lg = z[np.arange(len(z)), np.tile(np.arange(n), K)] - np.log(np.exp(z).sum(1))
        best = max(best, np.log2(n) + lg.mean() / np.log(2))
    return right / cnt, best
for nb in [int(v) for v in arg.get('bins', '1,5,12,25,50').split(',')]:
    x = feats(nb)
    for alpha in ((.2, .45, .7) if x.shape[2] <= 2000 else (.45, .7)):
        acc, bits = run(x, alpha)
        print(f'  {nb:3d} bins of {250 / nb:5.1f} ms ({x.shape[2]:5d} features), shrinkage {alpha}: named right {100 * acc:5.2f}%, {bits:5.2f} bits | {time.time() - t0:.0f}s', flush=True)
