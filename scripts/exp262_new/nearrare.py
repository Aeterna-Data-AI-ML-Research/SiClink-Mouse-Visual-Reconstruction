"""EXP262: which check characters have a much nearer relative among the rare characters (plango.py) than in the old practice set (pool.npz)? Pictures only. Writes /tmp/siclink262/nearrare.npz (old, new: likeness of the nearest picture, blurred, centred)"""
import numpy as np
from scipy.ndimage import gaussian_filter
f = lambda I: (lambda X: (X - X.mean(1, keepdims=True)) / np.linalg.norm(X - X.mean(1, keepdims=True), axis=1, keepdims=True))(gaussian_filter(I.astype('f4'), (0, 1.5, 1.5))[:, ::2, ::2].reshape(len(I), -1))
z, r = np.load('/tmp/siclink260/pool.npz'), np.load('/tmp/siclink262/poolrr.npz')
held = np.load('/tmp/siclink260/d_mice1_6_w0.npz')
held = held['held_ids'] if 'held_ids' in held.files else np.load('/tmp/siclink260/e_mice1_6_famb.npz')['held']
I = z['images']
k = np.flatnonzero(z['kind'] <= 1)
A, H = f(I[k]), f(I[held])
S = H @ A.T
S[np.arange(len(held)), np.searchsorted(k, held)] = -1
old = S.max(1)
B = r['images'][2748:]
new = np.concatenate([H @ f(B[i:i + 20000]).T for i in range(0, len(B), 20000)], 1)
j, new = new.argmax(1), new.max(1)
code = r['code'][2748:]
print(f'{len(held)} check characters: likeness of the nearest other real character, old set {old.mean():.3f}, rare set {new.mean():.3f}; rare one nearer by more than .05: {np.mean(new > old + .05):.1%}, by more than .1: {np.mean(new > old + .1):.1%}; likeness above .9: old {np.mean(old > .9):.1%}, rare {np.mean(new > .9):.1%}')
np.savez('/tmp/siclink262/nearrare.npz', held=held, old=old, new=new, code=code[j])
