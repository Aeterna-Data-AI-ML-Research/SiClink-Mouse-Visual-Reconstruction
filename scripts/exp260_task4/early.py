"""EXP260, diagnosis on training trials only: is there a repeatable part of the response before the picture can have reached the cortex (0 to 35 ms)? If so, repeats of a character share what came before them.
Share of the variance of a single trial that repeats of the same character have in common, by time window, averaged over the units (unit variance each), with a shuffled control.      usage: early.py"""
import numpy as np
U = '/Volumes/pics/kaggle/SiClink/Untitled/data/'
rng = np.random.default_rng(0)
for m in ('mice1', 'mice2'):
    for j in (1, 3, 6):
        D = U + ('raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset' if j == 6 else 'official_dataset')
        a = dict(np.load(f'{D}/train/{m}/session{j}.npz'))
        n, t = int(a['unit_index'].max()) + 1, len(a['trial_ptr']) - 1
        trial = np.repeat(np.arange(t), np.diff(a['trial_ptr']))
        o = np.argsort(a['target'], kind='stable')
        out = []
        for lo, hi in ((0, 15), (15, 35), (35, 60), (60, 120), (120, 250)):
            s = (a['spike_samples'] >= lo * 30) & (a['spike_samples'] < hi * 30)
            c = np.bincount(trial[s] * n + a['unit_index'][s], minlength=t * n).reshape(t, n).astype('f4')**.75
            x = c[o].reshape(2748, -1, n)
            x = x - x.mean((0, 1))
            v = x.var((0, 1)).clip(1e-6)
            K = x.shape[1]
            f = lambda x: float((((x.sum(1)**2).sum(0) - (x**2).sum((0, 1))) / (2748 * K * (K - 1)) / v).mean())
            sh = np.stack([x[rng.permutation(2748), k] for k in range(K)], 1)
            out.append(f'{lo}-{hi} ms {100 * f(x):.2f}% ({100 * f(sh):.2f})')
        print(m, 'recording', j, f'{K} repeats |', ', '.join(out), flush=True)
