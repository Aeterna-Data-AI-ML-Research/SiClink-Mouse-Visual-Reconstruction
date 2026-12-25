"""EXP260: features of one recording for Task 4 and its rehearsal (12 smooth time steps from 38 to 245 ms, counts to the power .75, normalized per unit and step on the training trials).
writes /tmp/siclink260/f_{mouse}_{recording}.npz: tr [2748, repeats, D], te [glyphs, 20, D], ids     recording 1-4: rehearsal, test = Task 1; 6: the real Task 4       usage: feats.py mouse recording"""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_blocks as B
U = Path('/Volumes/pics/kaggle/SiClink/Untitled/data')
m, j = sys.argv[1], int(sys.argv[2])
D = U / 'raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset' if j == 6 else U / 'official_dataset'
n = {'mice1': 125, 'mice2': 68}[m] if j == 6 else {'mice1': 134, 'mice2': 78}[m]
a = dict(np.load(D / f'train/{m}/session{j}.npz'))
b = dict(np.load(D / f'test/task{4 if j == 6 else 1}/{m}/session{j}.npz'))
x, y = B.extract_trial_features(a, n, 'rc12', 'pow75')[0], B.extract_trial_features(b, n, 'rc12', 'pow75')[0]
mu, sd = x.mean(0), x.std(0)
sd = np.where(sd < 1e-3, 1, sd)
x, y = (x - mu) / sd, (y - mu) / sd
o = np.argsort(a['target'], kind='stable')
x = x[o].reshape(2748, -1, n * 12).astype('f4')
y = y.reshape(-1, 20, n * 12).astype('f4')
np.savez(f'/tmp/siclink260/f_{m}_{j}.npz', tr=x, te=y, ids=b['sample_ids'])
c = np.concatenate([x.reshape(-1, n * 12)[::7], ]).std(0)
print(m, j, x.shape, y.shape, 'test trials: mean of the means', y.mean((0, 1)).mean().round(3), 'spread', y.reshape(-1, n * 12).std(0).mean().round(3))
