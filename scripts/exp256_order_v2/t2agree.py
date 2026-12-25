"""EXP256: agreement of the group solution for the real Task 2 session with earlier image answers (v10 public package, our EXP243). No labels involved."""
import sys, numpy as np
from nce import OUT; X2 = OUT.parent / 'exp252_neuroclip_t3'; D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'
pix = (np.load(D + 'train/pictures.npz')['images'] >= 128).astype('u1'); key = {p.tobytes(): i for i, p in enumerate(pix)}; ov, v10 = np.load(X2 / 'ours_t1t2.npz'), np.load(X2 / 'v10_t1t2.npz')
S = sys.argv[2] if len(sys.argv) > 2 else ''
for m in sys.argv[1:2]:
    z = np.load(OUT / f'groups_{m}_5{S}.npz'); g = z['R'].astype('f4').argmax(1); k = f'task2_{m}_session5'; ids = np.load(OUT / f'ev_{m}_5.npz')['ids']; assert (ov[k + '_ids'].astype(str) == ids).all(); rnd = np.random.default_rng(0).permutation(len(g))
    for n, x in (('v10', v10[k]), ('ours (EXP243)', ov[k])):
        a = np.array([key.get((q >= 128).astype('u1').tobytes(), -1) for q in x]); print(m, n, 'answers that are a training character', round(float((a >= 0).mean()), 3), '| same as the order solution', round(float((a == g).mean()), 4), '| shuffled', round(float((a == g[rnd]).mean()), 4), '| distinct', len(np.unique(g)))
