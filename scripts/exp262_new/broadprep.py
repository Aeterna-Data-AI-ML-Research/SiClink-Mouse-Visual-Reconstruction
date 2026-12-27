"""EXP262: makes the small upload for broadgpu.py: pictures as bits, predictions in 300 directions (half precision), error model, measured responses of the check characters (training recordings of the honest split). No test recording is read.
usage: broadprep.py mouse"""
import sys, time, zipfile
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit
from dec import T, data
t0, m = time.time(), sys.argv[1]
arg = dict(wide='1', each='22', steps='80', n='12', seed='0', lr='.4', fresh='20'); arg.update(q.split('=') for q in sys.argv[2:])
dev, each, steps, n, lr, temp = 'mps', int(arg['each']), int(arg['steps']), int(arg['n']), float(arg['lr']), 3.5
torch.manual_seed(int(arg['seed'])); rng = np.random.default_rng(int(arg['seed']))
D, N = Path('/tmp/siclink262'), 2748
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
lin = np.load(D / f'up_e/lin_{m}.npz')
rd = lambda t: (np.load(T / f'e_{m}_6_{t}.npz')['pred'].astype('f4') @ lin['lin'] + lin['off'])[N:]
z = np.load(T / 'pool.npz'); kind = z['kind']
fam, P, img, w = ['known', 'font', 'halves', 'strokes', 'rare'], [d['P'][:len(kind)]], [z['images'] >= 128], [np.array([1, 1, 1, .5])[kind]]
lab = [kind.astype(int)]
def add(name, p, x, f=None):
    f = np.ones(len(x), bool) if f is None else f
    fam.append(name) if name not in fam else None
    P.append(p[f].astype('f4')); img.append(x[f] >= 128); lab.append(np.full(f.sum(), fam.index(name))); w.append(np.ones(f.sum()))
add('rare', np.load(R / f'runs/exp262/cloud20/hvP_{m}_0.npy'), np.load(R / 'runs/exp262/cloud20/plango.npz')['images'])
g = np.load(D / 'gwn/gw_kept.npz'); gp = np.load(D / f'gwn/gwP_{m}.npy'); new = np.char.startswith(g['name'], 'new-'); gi = g['images']
add('new pairs', gp, gi, new)
g = np.load(D / 'so/gw_kept.npz'); s_ = np.char.startswith(g['name'], 'so'); gi = g['images']; gp = np.load(D / f'so/gwP_{m}.npy')
add('strokes out', gp, gi, s_)
zz = zipfile.ZipFile(D / 'gw/gw_kept.npz')                                          # 60,000 of the 209,733 glyphs of GlyphWiki, read in pieces
gp = np.load(D / f'gw/gwP_{m}.npy', mmap_mode='r'); f = np.zeros(len(gp), bool); f[np.random.default_rng(5).choice(len(gp), 60000, replace=False)] = True
with zz.open('images.npy') as fh:
    v = np.lib.format.read_magic(fh); shape = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(fh)[0]
    assert shape[0] == len(gp)
    gi = np.concatenate([np.frombuffer(fh.read(min(8192, shape[0] - a) * 4096), 'u1').reshape(-1, 64, 64)[f[a:a + 8192]] for a in range(0, shape[0], 8192)])
add('GlyphWiki', np.asarray(gp[f]), gi)
g = np.load(T / 'poolpx.npz'); c = g['code'][N:]; gi = g['images'][N:]; gp = rd('px')
add('first strokes', gp, gi, (c >= 200) & (c < 300)); add('last strokes', gp, gi, c >= 300)
if int(arg.get('wide', 0)):                                                       # the 24 small families of the set in use (Korean, kana, radicals, composed signs ...), with the weights in use (w_n.txt)
    g = np.load(T / 'poolw24s.npz'); gi = g['images'][N:]; kw = g['w'][N:]
    add('24 families', rd('w24s'), gi); w[-1] = kw
add('framed', rd('st'), np.load(T / 'poolst.npz')['images'][N:])
del g, gi, gp, z
P, img, lab, w = np.concatenate(P), np.concatenate(img), np.concatenate(lab), np.concatenate(w)
print(m, f'{len(P)} pictures:', {f: int((lab == i).sum()) for i, f in enumerate(fam)}, f'{time.time() - t0:.0f}s', flush=True)
h = d['held']
np.savez(D / f'up_b/b_{m}.npz', P=P.astype('f2'), H=d['H'], noise=d['noise'], held=h, one=d['one'][h][:, :5].mean(1).astype('f4'))
if m == 'mice1':
    np.savez_compressed(D / 'up_b/b_img.npz', bits=np.packbits(img.reshape(len(img), -1), axis=1), lab=lab.astype('i1'), w=w.astype('f4'), fam=np.array(fam))
print('saved', len(P), f'{time.time() - t0:.0f}s')
