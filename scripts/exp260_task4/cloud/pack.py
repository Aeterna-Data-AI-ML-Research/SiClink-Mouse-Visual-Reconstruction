"""EXP260: training inputs for the rented machine. Training trials only: no test recordings leave this computer.      usage: pack.py out_dir"""
import sys
from pathlib import Path
import numpy as np
T, o = Path('/tmp/siclink260'), Path(sys.argv[1])
o.mkdir(parents=True, exist_ok=True)
for f in sorted(T.glob('f_*.npz')):
    np.savez_compressed(o / f.name, tr=np.load(f)['tr'].astype('f2'))
p = np.load(T / 'pool.npz')
np.savez_compressed(o / 'pool.npz', **{k: p[k] for k in p.files})
for m in ('mice1', 'mice2'):
    t = np.load(T / f't_{m}.npz')
    np.savez(o / f't_{m}.npz', **{k: t[k] for k in t.files})
