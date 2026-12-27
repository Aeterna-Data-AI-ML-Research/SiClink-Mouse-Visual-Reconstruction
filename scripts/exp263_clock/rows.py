"""EXP263: do the ROW ORDER or the SAMPLE NUMBERS of the Task 3 test files say which character a row is? The hosts have ruled both out as a source (thread 772036), so this is only to know
whether such a cue exists (it would explain scores near 100 for mouse 2); nothing here is used anywhere. Uses our own decodes (mouse 1 about 93% right, mouse 2 about 69%).
usage: rows.py"""
import re
import numpy as np
from scipy.stats import spearmanr
D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/test/task3/'
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
J = np.load(R + 'joint_g3r.npz')
nx = np.where(J['p'] > .5, J['j'], -1)
dec, num, conf = {}, {}, {}
for m, tag in (('mice1', 'f5'), ('mice2', 'f4')):
    for s in range(1, 5):
        a = np.load(R + f'ctx_{tag}_{m}_{s}.npy').astype('f4')
        z = np.load(D + f'{m}/session{s}.npz', allow_pickle=True)
        ids = [str(x) for x in z['sample_ids']]
        n = np.array([int(re.findall(r'pic(\d+)', x)[0]) for x in ids])
        dec[m, s], num[m, s], conf[m, s] = a.argmax(1), n, a.max(1)
        if s == 1:
            print(f'{m}: decode {a.shape}, row sums {a.sum(1).mean():.2f}, column sums {a.sum(0).mean():.2f}; ids {ids[0]} .. {ids[-1]}; numbers rising with the row: {np.all(np.diff(n) > 0)}; range {n.min()}..{n.max()}')
keys = list(dec)
print('share of rows with the same decoded character, row by row (chance .0004):')
for i, a in enumerate(keys):
    print('   ' + f'{a[0]}_{a[1]}: ' + ' '.join(f'{np.mean(dec[a] == dec[b]):.4f}' for b in keys))
print('rank correlation between the row and: the decoded character number | the place of the decoded character in pass 0..4 of the recovered order (longest chain)')
pos = np.full((5, 2748), np.nan)
for p in range(5):
    hp = np.zeros(2748, bool); hp[nx[p][nx[p] >= 0]] = True
    best = []
    for c0 in np.flatnonzero(~hp):
        q, c = [], c0
        while c >= 0 and len(q) < 2748:
            q.append(c); c = nx[p, c]
        if len(q) > len(best): best = q
    pos[p, best] = np.arange(len(best))
for k in keys:
    d, r = dec[k], np.arange(2748)
    out = [spearmanr(r, d)[0]]
    for p in range(5):
        v = pos[p, d]; ok = ~np.isnan(v)
        out.append(spearmanr(r[ok], v[ok])[0])
    # neighbours in the file: are they neighbours in the order? share of rows whose next row's character follows (in any pass) the row's character
    foll = np.mean([(dec[k][i + 1] in nx[:, dec[k][i]]) for i in range(2747)])
    print(f'   {k[0]}_{k[1]}: ' + ' '.join(f'{v:+.3f}' for v in out) + f' | next row is the next character of the order: {foll:.4f} (chance .0018)')
