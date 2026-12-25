"""EXP256: accuracy of picks in the Task 2 session, estimated without labels from groups whose images the solver never saw: mean R(g, pick) / mean sum R^2 (R honest)"""
import sys, numpy as np
from nce import OUT
G = 2748; X2 = OUT.parent / 'exp252_neuroclip_t3'; pix = (np.load('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/pictures.npz')['images'] >= 128).astype('u1'); key = {q.tobytes(): i for i, q in enumerate(pix)}
for m, f in [q.split(':') for q in sys.argv[1:]]:
    R = np.load(OUT / f)['R'].astype('f8'); h = np.random.default_rng(11).permutation(G)[:int(.1 * G)]; r = R[h] / R[h].sum(1, keepdims=True); v = np.array([key[(x >= 128).astype('u1').tobytes()] for x in np.load(X2 / 'v10_t1t2.npz')[f'task2_{m}_session5']]); s = np.load(OUT / f't2_em_{m}.npy').argmax(1); k = np.arange(len(h)); d = (r**2).sum(1)
    for n, p in (('v10', v), ('own start', s)): x = r[k, p[h]]; b = [x[i].mean() / d[i].mean() for i in np.random.default_rng(0).integers(0, len(h), (400, len(h)))]; print(m, f, n, 'accuracy', round(x.mean() / d.mean(), 3), '+-', round(float(np.std(b)), 3))
