"""EXP260: are the kept-out characters among the practice images in another drawing? For each set: overlap (intersection over union, best of 25 shifts) with the most similar practice image that is not the image itself.
usage: near.py"""
import numpy as np, torch
from pathlib import Path
R = Path(__file__).resolve().parents[2]
p = np.load('/tmp/siclink260/pool.npz')
img, kind = p['images'] >= 128, p['kind']
te = np.random.default_rng(9).permutation(2748)[:343]
t1 = np.load(R / 'runs/exp257_t1_clean/t1_order.npz')['images']
rng = np.random.default_rng(0)
sets = {'kept-out training characters': (img[te], te), 'Task 1 characters': (t1 >= 128, None)}
for k, n in ((1, 'font characters'), (2, 'recombined'), (3, 'random strokes')):
    i = rng.choice(np.flatnonzero(kind == k), 343, replace=False)
    sets[n] = (img[i], i)
X = torch.tensor(img.reshape(len(img), -1), device='mps').half()
nx = X.float().sum(1)
for n, (a, own) in sets.items():
    b = torch.zeros(len(a), len(img), device='mps')
    for y in range(-2, 3):
        for x in range(-2, 3):
            q = torch.tensor(np.roll(a, (y, x), (1, 2)).reshape(len(a), -1).astype('f2'), device='mps')
            s = (q @ X.T).float()
            b = torch.maximum(b, s / (q.float().sum(1)[:, None] + nx - s))
    b = b.cpu().numpy()
    if own is not None:
        b[np.arange(len(a)), own] = 0
    b[:, te] = 0
    r = [np.sort(b[:, kind == k].max(1)) for k in range(4)]
    print(f'{n}: overlap with the nearest practice image, median by kind (training, font, recombined, strokes) {[round(float(np.median(x)), 3) for x in r]}; best of all: median {np.median(b.max(1)):.3f}, above .7: {(b.max(1) > .7).mean():.2f}, above .85: {(b.max(1) > .85).mean():.2f}')
    if n.startswith('kept'):
        np.save('/tmp/siclink260/near_held.npy', b.max(1))
