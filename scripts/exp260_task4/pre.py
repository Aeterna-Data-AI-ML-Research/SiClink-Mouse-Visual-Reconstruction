"""EXP260: does removing the part of each trial that is predictable from its first 35 ms (previous image, arousal; function of the v10 release, Apache-2.0) make the responses of session 6 cleaner?
Compares repeatable part and noise with and without. Writes the corrected features to /tmp/siclink260/g_{mouse}_{recording}.npz (format of feats.py).      usage: pre.py mouse recording"""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_blocks as B
import v10_encoder as E
U = Path('/Volumes/pics/kaggle/SiClink/Untitled/data')
m, j = sys.argv[1], int(sys.argv[2])
D = U / 'raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset' if j == 6 else U / 'official_dataset'
n = {'mice1': 125, 'mice2': 68}[m] if j == 6 else {'mice1': 134, 'mice2': 78}[m]
a, b = dict(np.load(D / f'train/{m}/session{j}.npz')), dict(np.load(D / f'test/task{4 if j == 6 else 1}/{m}/session{j}.npz'))
(xe, xp), (ye, yp) = (B.extract_trial_features(q, n, 'rc12', 'pow75') for q in (a, b))
o = np.argsort(a['target'], kind='stable')
K = len(o) // 2748
xe, xp = (q[o].reshape(2748, K, *q.shape[1:]) for q in (xe, xp))
ye, yp = (q.reshape(-1, 20, *q.shape[1:]) for q in (ye, yp))
old = np.load(f'/tmp/siclink260/f_{m}_{j}.npz')
x, y = B.preprocess_train_and_test_same_session(xe, xp, ye, yp)
x, y = x.reshape(2748, K, -1), y.reshape(len(y), 20, -1)
np.savez(f'/tmp/siclink260/g_{m}_{j}.npz', tr=x, te=y, ids=b['sample_ids'])


def info(t):
    d = t.shape[2]
    res = (t - t.mean(1, keepdims=True)).reshape(-1, d) * np.sqrt(t.shape[1] / (t.shape[1] - 1))
    z = t @ E.compute_whitener(res, alpha=.45)
    c = z - z.mean((0, 1))
    S = (np.einsum('nki,nlj->ij', c, c, optimize=True) - np.einsum('nki,nkj->ij', c, c, optimize=True)) / (len(t) * t.shape[1] * (t.shape[1] - 1))
    e = np.sort(np.linalg.eigvalsh((S + S.T) / 2))[::-1]
    return np.trace(S), e[:100].sum(), .5 * np.log2(1 + 20 * e[:100].clip(0)).sum()


for name, q in (('as before', old['tr']), ('corrected', x)):
    r = info(q)
    print(f'{m} {j} {name}: repeatable part in units of the trial noise {r[0]:.3f}, first 100 directions {r[1]:.3f}, information of a 20-trial average there {r[2]:.1f} bits')
