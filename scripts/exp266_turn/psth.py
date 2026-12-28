"""EXP266: are the Task 4 test trials of recording 6 aligned in time like its training trials? Population spike histogram (1 ms) of the test trials against the training trials: lag of the best match,
per-unit rates, spikes per trial, share of spikes in the first / last 25 ms. A time offset between the two would smear the time course of the test responses (they vary too little in the finer directions).
A DIAGNOSIS on this computer.      usage: psth.py"""
import numpy as np
D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'
import os
for m in ('mice1', 'mice2'):
    H = {}
    for name, p in (('train', f'train/{m}/session6.npz'), ('test', f'test/task4/{m}/session6.npz')):
        q = D + p
        if not os.path.exists(q): q = D.replace('official_dataset/', 'raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset/') + p
        z = np.load(q); s, u, tp = z['spike_samples'], z['unit_index'], z['trial_ptr']; nt = len(tp) - 1; nu = int(u.max()) + 1
        h = np.bincount(np.minimum(s // 30, 259), minlength=260)[:260] / nt
        pu = np.zeros((nu, 50)); np.add.at(pu, (u, np.minimum(s // 150, 49)), 1); pu /= nt
        H[name] = dict(h=h, pu=pu, per=len(s) / nt, mx=int(s.max()), mn=int(s.min()), nt=nt, last=np.diff(tp))
        print(f'{m} {name}: trials {nt}, spikes per trial {len(s) / nt:.1f}, spike sample range {s.min()} to {s.max()}, share of spikes in the first 25 ms {h[:25].sum() / h.sum():.4f}, last 25 ms {h[225:250].sum() / h.sum():.4f}, after 250 ms {h[250:].sum() / h.sum():.5f}')
    a, b = H['train']['h'][:250], H['test']['h'][:250]
    lags = range(-30, 31); cc = [np.corrcoef(a[max(0, -l):250 - max(0, l)], b[max(0, l):250 - max(0, -l)])[0, 1] for l in lags]
    print(f'   population histogram, test against training: correlation at lag 0 {cc[30]:.4f}; best lag {lags[int(np.argmax(cc))]} ms ({max(cc):.4f}); lags -10..10: ' + ' '.join(f'{c:.3f}' for c in cc[20:41:2]))
    print('   histogram, 10 ms steps, training:', np.round(a.reshape(25, 10).sum(1), 2)); print('   histogram, 10 ms steps, test    :', np.round(b.reshape(25, 10).sum(1), 2))
    ra, rb = H['train']['pu'], H['test']['pu']
    print(f'   per unit: correlation of the rates {np.corrcoef(ra.sum(1), rb.sum(1))[0, 1]:.4f}, ratio of the total rate test / training {rb.sum() / ra.sum():.3f}; correlation of the 5 ms time courses per unit, median {np.median([np.corrcoef(x, y)[0, 1] for x, y in zip(ra, rb) if x.sum() > .05]):.3f}')
    # time course lag per unit
    lg = []
    for x, y in zip(ra, rb):
        if x.sum() > .2:
            c = [np.corrcoef(x[max(0, -l):50 - max(0, l)], y[max(0, l):50 - max(0, -l)])[0, 1] for l in range(-4, 5)]; lg.append(int(np.argmax(c)) - 4)
    print('   best lag per unit in 5 ms steps (count):', dict(zip(*np.unique(lg, return_counts=True))))
