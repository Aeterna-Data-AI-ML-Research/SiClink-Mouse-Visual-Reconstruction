"""EXP271: the pictures of the best pairs of every shape (partem.py ... topk=) as a candidate pool, laid out as the other pools (the 2,748 training pictures first).
A pair = first half and second half of two characters of the hosts' font, each left where it stands in its own character.      usage: mkpool.py name top_file[,top_file] [k=1000]"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
name, tops = sys.argv[1], sys.argv[2].split(',')
K = int(dict(a.split('=') for a in sys.argv[3:]).get('k', 1000))
H = np.load('/tmp/siclink262/up_e/hv_0.npz')['images']
known, H = H[:2748], H[2748:2748 + 9511]
z = np.load(R / 'runs/exp262/cloud17/hv_index.npz')
assert len(H) == len(z['side'])
pairs = np.unique(np.concatenate([np.stack([t['a'][:, :K].ravel(), t['b'][:, :K].ravel()], 1) for t in map(np.load, tops)]), axis=0)
img = np.maximum(H[pairs[:, 0]], H[pairs[:, 1]])
img, first = np.unique(img.reshape(len(img), -1), axis=0, return_index=True)
pairs = pairs[first]
np.savez(f'/tmp/siclink260/{name}.npz', images=np.concatenate([known, img.reshape(-1, 64, 64)]), code=np.arange(2748 + len(img)), a=pairs[:, 0], b=pairs[:, 1])
print(f'{name}: {len(img)} different pictures from {len(tops)} file(s), {K} pairs per shape; ink {np.mean(img >= 128):.3f}')
