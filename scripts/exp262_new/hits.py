"""EXP262: pictures of the best candidates of the real shapes with the largest margin (exact.py fix=1): row 1 best picture, row 2 the picture believed on average (exp(evidence)), row 3 the best clearly different one.   A DIAGNOSIS on this computer.      usage: hits.py mouse [n=24]"""
import sys, zipfile
import numpy as np
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; n = int(dict(a.split('=') for a in sys.argv[2:]).get('n', 24)); D = Path('/tmp/siclink262')
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); P, noise, Q = d['P'], d['noise'], d['Q']; M = 300
D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / d['K'])
l_, q_ = np.linalg.eigh(C0); S = D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_ + np.diag(noise**2 / 20); L = np.linalg.cholesky(np.linalg.inv(S)).astype('f4')
g = lambda p: np.load(p).astype('f4')
parts = [('pool', P), ('rare', g(R / f'runs/exp262/cloud20/hvP_{m}_0.npy'))] + [(k, g(D / k / f'gwP_{m}.npy')) for k in ('gw', 'gwn', 'so')]
files = {'pool': T / 'pool.npz', 'rare': R / 'runs/exp262/cloud20/plango.npz', **{k: D / k / 'gw_kept.npz' for k in ('gw', 'gwn', 'so')}}
C = np.concatenate([p for _, p in parts]) @ L; at = np.cumsum([0] + [len(p) for _, p in parts]); n2 = .5 * (C**2).sum(1)


def images(ix):
    """pictures by position without reading whole files"""
    ix = np.asarray(ix); o = np.zeros((len(ix), 64, 64), 'u1')
    for j, (k, _) in enumerate(parts):
        s = np.flatnonzero((ix >= at[j]) & (ix < at[j + 1]))
        if not len(s): continue
        with zipfile.ZipFile(files[k]) as z, z.open('images.npy') as fh:
            v = np.lib.format.read_magic(fh); (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(fh)
            p = 0
            for i in s[np.argsort(ix[s])]:
                q = int(ix[i] - at[j])
                if q > p: 
                    left = (q - p) * 4096
                    while left: left -= len(fh.read(min(left, 1 << 24)))
                if q >= p: last = np.frombuffer(fh.read(4096), 'u1').reshape(64, 64); p = q + 1
                o[i] = last
    return o


e = np.load(D / f'exactfix_{m}.npz'); o = np.argsort(-e['margin'])[:n]; q = Q[o].astype('f4') @ L
top, w, sec = [], [], []
for a in range(n):
    s = C @ q[a] - n2; k = np.argsort(-s)[:40]; b = k[0]; far = ((C[k] - C[b])**2).sum(1) >= 12
    top.append(k); p = np.exp((s[k] - s[b]) / 2); w.append(p / p.sum()); sec.append(k[far][0] if far.any() else k[-1])
top = np.array(top); I = images(top.ravel()).reshape(n, 40, 64, 64); J = images(sec)
rows = [np.concatenate(I[:, 0], 1), np.concatenate(np.einsum('nk,nkyx->nyx', np.array(w), I).clip(0, 255).astype('u1'), 1), np.concatenate(J, 1)]
h = n // 2 * 64
im = np.concatenate([np.concatenate([r[:, :h] for r in rows]), np.full((8, h), 90, 'u1'), np.concatenate([r[:, h:] for r in rows])])
Image.fromarray(im).resize((im.shape[1] * 3 // 2, im.shape[0] * 3 // 2)).save(f'/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/hits_{m}.png')
print(' '.join(f'{j}:{e["margin"][j]:.0f}' for j in o))
