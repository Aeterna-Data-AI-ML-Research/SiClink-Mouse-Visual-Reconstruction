"""EXP262: the broad practice set for the next final drawings, in one file: strokes out (60,352), new pairs (48,257), 60,000 GlyphWiki glyphs (the same as in the test, seed 5), first and last strokes (62,734), framed (21,560). Training pictures first, code = family.
Also the matrices that turn predicted responses into the 300 directions of the belief (from the full models), so that the rented machine sends back small files.  No Task 4 recording is read except by dec.data, which only averages them for this computer and is not part of the output.
usage: makebd.py      -> /tmp/siclink260/poolbd.npz, /tmp/siclink262/up_bd/{poolbd.npz (compressed), linG_{mouse}.npz}"""
import sys, zipfile
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
D, N, O = Path('/tmp/siclink262'), 2748, Path('/tmp/siclink262/up_bd')
tr = np.load(D / 'up_e/train2748.npz'); tr = tr[tr.files[0]]
X, c = [tr], [np.zeros(N, 'i8')]
def add(k, x): X.append(x); c.append(np.full(len(x), k)); print(k, len(x), flush=True)
z = np.load(D / 'so/gw_kept.npz'); add(1, z['images'][np.char.startswith(z['name'], 'so')])
z = np.load(D / 'gwn/gw_kept.npz'); add(2, z['images'][np.char.startswith(z['name'], 'new-')])
with zipfile.ZipFile(D / 'gw/gw_kept.npz') as zz, zz.open('images.npy') as fh:
    v = np.lib.format.read_magic(fh); n = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(fh)[0][0]
    f = np.zeros(n, bool); f[np.random.default_rng(5).choice(n, 60000, replace=False)] = True
    add(3, np.concatenate([np.frombuffer(fh.read(min(8192, n - a) * 4096), 'u1').reshape(-1, 64, 64)[f[a:a + 8192]] for a in range(0, n, 8192)]))
z = np.load(T / 'poolpx.npz'); add(4, z['images'][N:])
z = np.load(T / 'poolst.npz'); add(5, z['images'][N:])
X, c = np.concatenate(X), np.concatenate(c)
np.savez(T / 'poolbd.npz', images=X, code=c); np.savez_compressed(O / 'poolbd.npz', images=X, code=c)
del X
for m in ('mice1', 'mice2'):
    d = data(m, 6, '_GXV', 300, .5, None, 'oofg'); np.savez(O / f'linG_{m}.npz', lin=d['lin'], off=d['off'])
print('saved', len(c))
