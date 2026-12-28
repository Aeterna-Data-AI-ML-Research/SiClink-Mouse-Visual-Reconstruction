"""EXP265: timeres.py with a proper linear-Gaussian reading. Plain templates of 3 repeats are too noisy in many dimensions (accuracy fell to chance), so:
per fold (one repeat left out): noise covariance (pooled, shrunk) and signal covariance (cross-covariance between DIFFERENT template repeats, so free of noise) from the template repeats;
directions = eigenvectors of the whitened signal covariance, eigenvalue = signal-to-noise of one trial; templates shrunk per direction (Wiener), predictive variance per direction; Gaussian log likelihood.
Printed: named right among 2,748, bits per trial (log2 2748 + mean log2 posterior of the true character), for several numbers of directions.
usage: timeres2.py mouse recording [bins=1,5,12,25,50] [tf=sqrt|bin] [win=0,250]"""
import sys, time
from pathlib import Path
import numpy as np
t0 = time.time(); m, j = sys.argv[1], int(sys.argv[2]); arg = dict(a.split('=') for a in sys.argv[3:])
U = Path('/Volumes/pics/kaggle/SiClink/Untitled/data')
D = U / 'raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset' if j == 6 else U / 'official_dataset'
a = np.load(D / f'train/{m}/session{j}.npz'); tp, ss, ui, tg = a['trial_ptr'], a['spike_samples'], a['unit_index'], a['target']
N, nu = len(tg), int(ui.max()) + 1; tr = np.repeat(np.arange(N), np.diff(tp))
o = np.argsort(tg, kind='stable'); rank = np.empty(N, int); rank[o] = np.arange(N); K = N // 2748; n = 2748
w0, w1 = (float(v) * 30 for v in arg.get('win', '0,250').split(','))
print(f'{m} recording {j}: {N} trials, {K} repeats, {nu} units, {len(ss) / N:.0f} spikes per trial', flush=True)
def feats(nb):
    keep = (ss >= w0) & (ss < w1); b = np.minimum(((ss[keep] - w0) * nb // (w1 - w0)).astype(int), nb - 1)
    x = np.bincount((rank[tr[keep]] * nu + ui[keep]) * nb + b, minlength=N * nu * nb).reshape(n, K, nu * nb).astype('f4')
    return np.minimum(x, 1) if arg.get('tf') == 'bin' else np.sqrt(x + .375)
def run(x, alpha, ranks):
    Dm = x.shape[2]; out = {r: [0, 0.] for r in ranks}; lam_all = []
    for k in range(K):
        oth = [i for i in range(K) if i != k]; Kt = len(oth); xt = x[:, oth] - x[:, oth].mean(0); tm = xt.mean(1); r = (xt - tm[:, None]).reshape(-1, Dm)
        S = (r.T @ r / (n * (Kt - 1))).astype('f8'); l, E = np.linalg.eigh(S); l = l.clip(1e-9); Wh = E / np.sqrt((1 - alpha) * l + alpha * l.mean())
        z = (xt.reshape(-1, Dm) @ Wh.astype('f4')).reshape(n, Kt, Dm).astype('f8')
        tot = z.sum(1); Sb = (tot.T @ tot - np.einsum('nkd,nke->de', z, z)) / (n * Kt * (Kt - 1))      # cross-covariance between different repeats
        Sb = (Sb + Sb.T) / 2; nz = np.einsum('nkd,nke->de', z - z.mean(1, keepdims=True), z - z.mean(1, keepdims=True)) / (n * (Kt - 1))
        lam, V = np.linalg.eigh(Sb); lam, V = lam[::-1], V[:, ::-1]
        nv = np.einsum('dk,de,ek->k', V, nz, V)                                 # noise variance of one trial along each direction (near 1)
        lam_all.append(lam[:max(ranks)])
        zt = ((x[:, k] - x[:, oth].mean((0, 1))) @ Wh.astype('f4')).astype('f8') @ V; tv = z.mean(1) @ V
        for r_ in ranks:
            la, nn = lam[:r_].clip(1e-6), nv[:r_]; g = Kt * la / (Kt * la + nn); mu = tv[:, :r_] * g; var = nn + la * nn / (Kt * la + nn)
            A, Bm = zt[:, :r_] / np.sqrt(var), mu / np.sqrt(var)
            ll = -.5 * ((A**2).sum(1)[:, None] + (Bm**2).sum(1)[None] - 2 * A @ Bm.T)
            out[r_][0] += (ll.argmax(1) == np.arange(n)).sum(); ll = ll - ll.max(1, keepdims=True)
            out[r_][1] += (ll[np.arange(n), np.arange(n)] - np.log(np.exp(ll).sum(1))).sum() / np.log(2)
    lam = np.mean(lam_all, 0)
    return {r_: (100 * v[0] / (n * K), np.log2(n) + v[1] / (n * K)) for r_, v in out.items()}, lam
for nb in [int(v) for v in arg.get('bins', '1,5,12,25,50').split(',')]:
    x = feats(nb); ranks = [r_ for r_ in (20, 40, 78, 150, 300, 600) if r_ <= x.shape[2]]
    for alpha in (.2, .5):
        res, lam = run(x, alpha, ranks)
        print(f'  {nb:3d} bins of {(w1 - w0) / 30 / nb:5.1f} ms, shrinkage {alpha}: ' + ' | '.join(f'{r_} dir. {a_:5.2f}% {b_:5.2f} bits' for r_, (a_, b_) in res.items()) + f' | signal-to-noise of the first directions {lam[:4].round(2)}, sum of the positive ones {lam[lam > 0].sum():.1f} | {time.time() - t0:.0f}s', flush=True)
