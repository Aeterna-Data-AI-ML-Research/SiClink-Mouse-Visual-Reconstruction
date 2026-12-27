"""EXP262: is the true picture of a new Task 4 shape among the practice images (for example as a rare character of the font)? If it is, one image should stand out the way a check character's own image does.
Compared at the same noise (5 repeats): check characters with their own image in the set / with it taken out / real shapes (5 of their 20 repeats, 4 draws).
Measures at temperature 1: probability of the best image, lead of the best over the second (nats), and which kind the best image is. A DIAGNOSIS on this computer, nothing is fed back.   usage: inset.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]
rng = np.random.default_rng(1)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held = d['P'], d['Y'], d['noise'], d['H'], d['held']
kind = np.load(T / 'pool.npz')['kind']
names = ['known', 'font', 'two halves', 'strokes']
f = np.load(T / f'f_{m}_6.npz')
Z = (f['te'].astype('f4').reshape(-1, f['te'].shape[2]) @ d['lin']).reshape(300, 20, -1) + d['off']


def stats(name, q, K, drop=None):
    A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K))
    PA = P @ A
    h = .5 * (PA * P).sum(1)
    pm, lead, bk, own = [], [], [], []
    for i in range(0, len(q), 64):
        e = q[i:i + 64] @ PA.T - h
        if drop is not None:
            e[np.arange(len(e)), drop[i:i + 64]] = -1e9
        s = np.sort(e, 1)
        w = np.exp(e - s[:, -1:])
        pm.append(1 / w.sum(1)); lead.append(s[:, -1] - s[:, -2]); bk.append(kind[e.argmax(1)])
    pm, lead, bk = np.concatenate(pm), np.concatenate(lead), np.concatenate(bk)
    print(f'   {name:58s} probability of the best image: mean {pm.mean():.3f}, above .5: {np.mean(pm > .5):5.1%}, above .9: {np.mean(pm > .9):5.1%} | lead over the second: median {np.median(lead):.2f}, above 3: {np.mean(lead > 3):5.1%}, above 6: {np.mean(lead > 6):5.1%} | '
          f'best image is ' + ', '.join(f'{n} {np.mean(bk == k):.0%}' for k, n in enumerate(names)), flush=True)
    return pm, lead


print(f'{m}: practice set of {len(P)} images', flush=True)
stats('check characters, 5 repeats, own image in the set', Y[held], 5)
stats('check characters, 5 repeats, own image taken out', Y[held], 5, held)
for t in range(3):
    q = np.stack([Z[i, rng.choice(20, 5, replace=False)].mean(0) for i in range(300)])
    stats(f'real shapes, 5 of their 20 repeats (draw {t + 1})', q, 5)
pm, lead = stats('real shapes, all 20 repeats', Z.mean(1), 20)
np.savez(f'/tmp/siclink262/inset_{m}.npz', pm=pm, lead=lead)
# simulated from the model at 20 repeats: font characters with / without their own image
font = rng.choice(np.flatnonzero(kind == 1), 300, replace=False)
sim = P[font] + rng.normal(size=(300, P.shape[1])).astype('f4') @ H.T + rng.normal(size=(300, P.shape[1])).astype('f4') * noise / 20**.5
stats('simulated font characters, 20 repeats, own image in the set', sim, 20)
stats('simulated font characters, 20 repeats, own image taken out', sim, 20, font)
