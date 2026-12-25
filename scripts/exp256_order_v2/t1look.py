"""EXP256: what do the published Task 1 answers look like? 340 characters x 8 recordings: do the recordings use the same characters, how often do they agree"""
import numpy as np, collections
from nce import OUT; X2 = OUT.parent / 'exp252_neuroclip_t3'; v = np.load(X2 / 'v10_t1t2.npz'); ks = [k for k in v.files if k.startswith('task1')]; print(ks, v[ks[0]].shape)
S = {k: [x.tobytes() for x in (v[k] >= 128).astype('u1')] for k in ks if not k.endswith('_ids')}
allc = collections.Counter(b for s in S.values() for b in s); print('distinct images', len(allc), '| how many recordings share an image', collections.Counter(allc.values()))
print('images used twice inside one recording', {k: len(s) - len(set(s)) for k, s in S.items()})
pix = (np.load('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/pictures.npz')['images'] >= 128).astype('u1'); key = {q.tobytes() for q in pix}; print('Task 1 images that are training characters', sum(b in key for b in allc))
