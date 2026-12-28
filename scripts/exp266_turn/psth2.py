"""EXP266: the Task 4 test trials answer later and weaker at stimulus onset than the training trials of the same recording (psth.py). Is that what LIGHTER pictures do? Population histogram (10 ms) of the training
trials of recording 6 by ink of the shown character (five equal groups) and by its height / width, beside the test trials; then a fit of the test histogram as a training histogram of some ink (straight line in ink per time step).
A DIAGNOSIS on this computer.      usage: psth2.py"""
import numpy as np, os
D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'
pics = np.load(D + 'train/pictures.npz'); pics = pics[pics.files[0]]; B = pics >= 128; ink = B.mean((1, 2))
hgt = B.any(2).sum(1); wid = B.any(1).sum(1)
F = lambda p: D + p if os.path.exists(D + p) else D.replace('official_dataset/', 'raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset/') + p
def hist(s, tp, sel=None, step=300):
    tr = np.repeat(np.arange(len(tp) - 1), np.diff(tp)); k = np.ones(len(s), bool) if sel is None else sel[tr]
    return np.bincount(np.minimum(s[k] // step, 7500 // step - 1), minlength=7500 // step) / (len(tp) - 1 if sel is None else sel.sum())
for m in ('mice1', 'mice2'):
    z = np.load(F(f'train/{m}/session6.npz')); s, tp, tg = z['spike_samples'], z['trial_ptr'], z['target']
    t = np.load(F(f'test/task4/{m}/session6.npz')); ht = hist(t['spike_samples'], t['trial_ptr'])
    it = ink[tg]; ed = np.quantile(it, [0, .2, .4, .6, .8, 1]); print(f'{m}: ink of the training characters, five groups, mean: ' + ' '.join(f'{it[(it >= a) & (it <= b)].mean():.3f}' for a, b in zip(ed[:-1], ed[1:])))
    sl = slice(4, 16); print('   10 ms steps from 40 to 160 ms            ' + ' '.join(f'{x:6d}' for x in range(40, 160, 10)))
    rows = []
    for g, (a, b) in enumerate(zip(ed[:-1], ed[1:])):
        h = hist(s, tp, (it >= a) & (it <= b)); rows.append(h); print(f'   training, ink group {g + 1} ({it[(it >= a) & (it <= b)].mean():.3f})        ' + ' '.join(f'{x:6.2f}' for x in h[sl]) + f' | all 250 ms {h.sum():.1f}')
    print('   TEST (new shapes)                        ' + ' '.join(f'{x:6.2f}' for x in ht[sl]) + f' | all 250 ms {ht.sum():.1f}')
    # straight line in ink per time step, fitted on single training trials' group means (20 groups), then the ink that explains the test histogram best
    e20 = np.quantile(it, np.linspace(0, 1, 21)); X, Y = [], []
    for a, b in zip(e20[:-1], e20[1:]):
        k = (it >= a) & (it <= b); X.append(it[k].mean()); Y.append(hist(s, tp, k))
    X, Y = np.array(X), np.array(Y); A = np.c_[np.ones(20), X]; co = np.linalg.lstsq(A, Y, rcond=None)[0]
    grid = np.linspace(-.1, .4, 501); err = [((co[0] + g * co[1] - ht)[5:14]**2).sum() for g in grid]; g0 = grid[int(np.argmin(err))]
    print(f'   ink that explains the test histogram from 50 to 140 ms: {g0:.3f} (left-over error {min(err)**.5:.2f}; at ink .17: {(((co[0] + .17 * co[1] - ht)[5:14]**2).sum())**.5:.2f}; training groups lie within {np.sqrt(((A @ co - Y)[:, 5:14]**2).sum(1)).mean():.2f} of the line)')
    print('   slope per .01 of ink, 40 to 160 ms       ' + ' '.join(f'{x / 100:6.3f}' for x in co[1][sl]))
    for name, v in (('height', hgt[tg]), ('width', wid[tg])):
        lo, hi = v <= np.quantile(v, .2), v >= np.quantile(v, .8)
        print(f'   {name}: lowest fifth ({v[lo].mean():.1f} px) ' + ' '.join(f'{x:6.2f}' for x in hist(s, tp, lo)[sl])); print(f'   {name}: highest fifth ({v[hi].mean():.1f} px)' + ' '.join(f'{x:6.2f}' for x in hist(s, tp, hi)[sl]))
