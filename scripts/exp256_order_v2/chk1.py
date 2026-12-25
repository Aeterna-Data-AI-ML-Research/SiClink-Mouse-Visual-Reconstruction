import numpy as np
from nce import OUT
X2 = OUT.parent / 'exp252_neuroclip_t3'; G = 2748
pix = (np.load('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/pictures.npz')['images'] >= 128).astype('u1'); key = {q.tobytes(): i for i, q in enumerate(pix)}
v = np.array([key[(x >= 128).astype('u1').tobytes()] for x in np.load(X2 / 'v10_t1t2.npz')['task2_mice1_session5']]); t = np.load(OUT / 'groups_mice1_5.npz')['R'].argmax(1); e = np.exp(np.load(OUT / 't2_em_mice1.npy')); s = e.argmax(1); c = e.max(1)
print('mouse 1: v10 right', (v == t).mean(), 'start right', (s == t).mean(), 'agree', (v == s).mean(), 'right when agree', (t == s)[v == s].mean())
for a, b in ((0, .1), (.1, .3), (.3, .6), (.6, .9), (.9, 1.01)): k = (c >= a) & (c < b); print('  claims', a, b, 'n', k.sum(), 'right', round((s == t)[k].mean(), 3))
