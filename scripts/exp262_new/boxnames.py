"""EXP262: names of the best candidates for the box shapes, by sort (boxsort.py).      A DIAGNOSIS on this computer, nothing is fed back.      usage: boxnames.py mouse [layout=1]"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; g = int(sys.argv[2]) if len(sys.argv) > 2 else 1; D = Path('/tmp/siclink262'); N = 2748
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); Q, noise = d['Q'].astype('f4'), d['noise']
D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / 5)
l_, q_ = np.linalg.eigh(C0); L = np.linalg.cholesky(np.linalg.inv(D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_ + np.diag(noise**2 / 20))).astype('f4')
z = np.load(D / 'up_b/b_img.npz'); lab, fam = z['lab'].astype(int), [str(x) for x in z['fam']]; P = np.load(D / f'up_b/b_{m}.npz')['P'].astype('f4') @ L
s = np.load(D / f'layout_{m}.npz'); by, lay = s['by'], s['lay']
p = np.load(T / 'pool.npz'); print('pool', p.files); 
name = np.array([''] * len(lab), dtype='U40'); k0 = [k for k in p.files if p[k].ndim == 1 and p[k].dtype.kind in 'iU' and k != 'kind']
print({k: (p[k].dtype, len(p[k]), p[k][2748:2752]) for k in p.files if p[k].ndim == 1})
cs = open('/Volumes/pics/kaggle/SiClink/Untitled/.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines(); print('table', len(cs))
np.save(D / 'lab_counts.npy', np.bincount(lab)); print({f: int((lab == i).sum()) for i, f in enumerate(fam)})
