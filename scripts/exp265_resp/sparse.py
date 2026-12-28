"""EXP265: is the repeatable response that the models miss carried by rarely firing, selective units? Per unit: spikes per trial, how many characters drive it,
its part of the information (repeatable / trial variance, summed over its 12 time parts) and of the missed information. Training trials of session 6 only.   usage: sparse.py mouse"""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_blocks as B
m = sys.argv[1]; n = {'mice1': 125, 'mice2': 68}[m]
D = Path('/Volumes/pics/kaggle/SiClink/Untitled/data/raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset')
a = dict(np.load(D / f'train/{m}/session6.npz'))
print({k: (v.shape, str(v.dtype)) for k, v in a.items()})
x = B.extract_trial_features(a, n, 'rc12', 'raw')[0] if False else None
rep, err, within = np.load(f'/tmp/siclink262/where_{m}.npy')
info, miss = (rep / within).reshape(n, 12).sum(1), (err / within).reshape(n, 12).sum(1)
np.save(f'/tmp/siclink262/sparse_{m}.npy', np.stack([info, miss]))
print(f'{m}: information (sum over features of repeatable / trial variance) {info.sum():.2f}, missed {miss.sum():.2f} = {miss.sum() / info.sum():.2f}')
