"""EXP262: does the corrected model error (errfix.py) and a sharper belief give better drawings with 20 repeats? Judge: check characters no network has seen (their pictures and all near relatives are out of the candidates), the half that did not
take part in the correction; response = prediction + their measured rest, shrunk per direction to the size it has with 20 trials. Practice set: broad, weight 1. Drawing as in broadgpu.py. Training recordings and open pictures only.
usage: errgpu.py mouse [each=171] [steps=60] [n=16] [seed=0]"""
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
R = Path('/workspace/siclink')
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit
t0, m = time.time(), sys.argv[1]
arg = dict(each='171', steps='60', n='16', seed='0', lr='.4', fresh='20', full='0', part='256', cut='.6'); arg.update(q.split('=') for q in sys.argv[2:])
dev, each, steps, n, lr, temp = 'cuda', int(arg['each']), int(arg['steps']), int(arg['n']), float(arg['lr']), 3.5
torch.manual_seed(int(arg['seed'])); rng = np.random.default_rng(int(arg['seed']))
D = T = Path('/tmp/siclink260')
z, d = np.load(D / 'b_img.npz'), dict(np.load(D / f'b_{m}.npz'))
img = np.unpackbits(z['bits'], axis=1).reshape(-1, 64, 64).astype(bool); lab, w, fam = z['lab'].astype(int), z['w'].astype('f8'), [str(x) for x in z['fam']]
P = d['P'].astype('f4')
NEW = ['mixed', 'altered', 'replaced']
if int(arg.get('nk', 0)):                                                         # nk=1: the three kinds of newkinds.py as well, an arm of their own on top of 'broad 1'
    q = np.load(D / 'poolnk.npz'); l_ = np.load(D / f'lin_{m}.npz'); c = q['code'][2748:]
    P = np.concatenate([P, np.load(D / f'e_{m}_6_nk.npz')['pred'][2748:].astype('f4') @ l_['lin'] + l_['off']])
    img = np.concatenate([img, q['images'][2748:] >= 128]); lab = np.r_[lab, len(fam) + c - 1]; w = np.r_[w, np.ones(len(c))]; fam += NEW
ARMS = {'in use, 3.5': ('Ea', 3.5), 'corrected, 2.5': ('Et', 2.5), 'corrected, 3.5': ('Et', 3.5), 'corrected, 1.7': ('Et', 1.7), 'in use, 2.5': ('Ea', 2.5)}
ink = img.reshape(len(img), -1).mean(1)
h_ = np.load(D / f'errhalf_{m}.npz'); M = P.shape[1]
WH = {k: np.linalg.cholesky(np.linalg.inv((h_[k] + np.diag(h_['noise2'] / 20)).astype('f8'))).astype('f4') for k in ('Ea', 'Et')}
WP = {k: P @ L for k, L in WH.items()}
base = np.isin(lab, [fam.index(f) for f in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam])
ok = base.copy(); ok[d['held']] = False                                            # check characters are never candidates
B = img.reshape(len(img), -1); s1 = B.sum(1).astype('f4')
k_ = h_['judge'][:each]; ids = d['held'][k_]; q = P[ids] + (d['one'][k_] - P[ids]) * h_['scale']
x = np.concatenate([B[ids].astype('f4') @ B[a:a + 16384].astype('f4').T for a in range(0, len(B), 16384)], 1); iou = x / (s1[ids][:, None] + s1 - x)
LL = {}
for a, (k, t) in ARMS.items():
    e = ((q @ WH[k]) @ WP[k].T - .5 * (WP[k]**2).sum(1)) / t + np.log(np.where(base, w, 1.)).astype('f4'); e[:, ~ok & base] = -1e9; e[iou > .5] = -1e9; LL[a] = e.astype('f4')
truth, names = ids, np.array(['check'] * len(ids)); print(f'{m}: {len(ids)} characters, near relatives out {(iou > .5).sum(1).mean():.0f} each | {time.time() - t0:.0f}s', flush=True)
del iou, x, WP
del B
src = (R / 'scripts/exp260_task4/mbr.py').read_text()                              # the drawing step itself, unchanged
FULL = int(arg['full']); FRESH = int(arg['fresh'])
a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:c_].replace("int(arg.get('fresh', 20))", 'FRESH').replace("int(arg.get('full', 0))", 'FULL') + src[c_:e_])
bi = torch.as_tensor(img.astype('u1'), device='cpu')
res = {}
for a in LL:
    l = torch.as_tensor(LL[a])
    pr = torch.softmax(l, 1)
    idx = torch.multinomial(pr, 1024, replacement=True)
    class St:                                                                       # samples of the belief, on the processor
        shape = (len(l), 1024); device = torch.device('cpu')
        def __init__(s, ix): s.ix = ix
        def __getitem__(s, i): return bi[s.ix[i]] * 255 if isinstance(i, tuple) else St(s.ix[i])
    s0 = bi[l.argmax(1)].float().to(dev) * .9 + .05
    x, e0, e1 = improve(torch.zeros(len(l), 1, device=dev), s0, 1., St(idx))
    x = (x * 255).round().byte().cpu().numpy()
    res[a] = ocfdiff.fast(x.astype('f4') / 255, img[truth].astype('u1'))
    u = res['in use, 3.5']; k2 = (1 / pr.pow(2).sum(1)).median()
    print(f'{m} {a:16s} expected {e1:5.1f}, official {res[a].mean():6.2f} | against in use {(res[a] - u).mean():+.2f} +- {(res[a] - u).std() / len(u)**.5:.2f} | pictures believed {k2:.0f} | {time.time() - t0:.0f}s', flush=True)
    np.savez(R / f'out/err_{m}_{arg["seed"]}.npz', truth=truth, **{k.replace(' ', '_').replace(',', ''): v for k, v in res.items()})
print('finished')
