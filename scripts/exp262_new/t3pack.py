"""EXP262: beliefs of hidden TRAINING trials of Task 3 (rehearsal) in one small file for the rented machine.    usage: t3pack.py mouse decode [n=600]   (run in scripts/exp256_order_v2)"""
import sys
import numpy as np
sys.path.insert(0, '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2')
sys.path.insert(0, '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp252_neuroclip_t3')
from imgs import OUT, X2, G, hidden, sparse, dense
from ocf_table import pix
m, name, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 600
U = np.load(X2 / 'table2.npy').astype('f4')
Q = np.concatenate([dense(*sparse(np.load(OUT / f'ctx_{name}_{m}_{j}.npy', mmap_mode='r')[G:])) for j in range(1, 5)]).astype('f4')
H = np.concatenate([hidden(m, j) for j in range(1, 5)])
mx, eu = Q.max(1), Q @ U.T
pick = np.where(mx > .5, Q.argmax(1), eu.argmax(1))
k = np.random.default_rng(0).permutation(np.flatnonzero(mx < .95))[:n]
np.savez_compressed(f'/tmp/siclink262/t3_{m}.npz', Q=Q[k].astype('f4'), pick=pick[k], true=H[k], mx=mx[k], all_mx=mx, pix=(pix > .5).astype('u1'), gray=np.asarray(pix, 'f4').astype('f2'))
print(m, name, len(H), 'hidden trials, chosen', len(k), 'share below 95%', round(float((mx < .95).mean()), 3), pix.shape, pix.dtype, float(pix.max()))
