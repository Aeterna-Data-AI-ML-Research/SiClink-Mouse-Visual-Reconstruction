"""EXP262: quick stand-in for errgpu.py on this computer, without drawing: of the 8 most believed pictures the one with the best expected OCF (32 samples of the belief, shifts only) is taken, and scored by the official scorer.
Only for comparing settings of the belief (error matrix, temperature); real drawings decide. Same judge characters, same candidates.      usage: errproxy.py mouse [each=96] [arms=Ea:3.5,Et:2.5,...]"""
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit
t0, m = time.time(), sys.argv[1]
arg = dict(arms='Ea:3.5,Ea:2.5,Et:3.5,Et:2.5,Et:1.7', each='96', steps='60', n='16', seed='0', lr='.4', fresh='20', full='0', part='256', cut='.6'); arg.update(q.split('=') for q in sys.argv[2:])
dev, each, steps, n, lr, temp = 'mps', int(arg['each']), int(arg['steps']), int(arg['n']), float(arg['lr']), 3.5
torch.manual_seed(int(arg['seed'])); rng = np.random.default_rng(int(arg['seed']))
D = T = Path('/tmp/siclink262/up_b')
z, d = np.load(D / 'b_img.npz'), dict(np.load(D / f'b_{m}.npz'))
img = np.unpackbits(z['bits'], axis=1).reshape(-1, 64, 64).astype(bool); lab, w, fam = z['lab'].astype(int), z['w'].astype('f8'), [str(x) for x in z['fam']]
P = d['P'].astype('f4')
NEW = ['mixed', 'altered', 'replaced']
if int(arg.get('nk', 0)):                                                         # nk=1: the three kinds of newkinds.py as well, an arm of their own on top of 'broad 1'
    q = np.load(D / 'poolnk.npz'); l_ = np.load(D / f'lin_{m}.npz'); c = q['code'][2748:]
    P = np.concatenate([P, np.load(D / f'e_{m}_6_nk.npz')['pred'][2748:].astype('f4') @ l_['lin'] + l_['off']])
    img = np.concatenate([img, q['images'][2748:] >= 128]); lab = np.r_[lab, len(fam) + c - 1]; w = np.r_[w, np.ones(len(c))]; fam += NEW
ARMS = {k: (k.split(':')[0], float(k.split(':')[1])) for k in arg['arms'].split(',')}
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
res, first = {}, None
A, C, G = 8, 32, 4
for a in LL:
    l = torch.as_tensor(LL[a]); pr = torch.softmax(l, 1); top = l.topk(A, 1).indices.numpy(); smp = torch.multinomial(pr, C, replacement=True).numpy()
    ex = np.zeros((len(l), A))
    with torch.no_grad():
        for i in range(0, len(l), G):
            y = torch.as_tensor(img[smp[i:i + G]].astype('f4')).to(dev); c = torch.as_tensor(img[top[i:i + G]].astype('f4')).to(dev)
            q = c.flatten(0, 1); yy = y[:, None].expand(-1, A, -1, -1, -1).flatten(0, 1)
            ex[i:i + G] = score(q, targets(q, yy)).mean(1).view(-1, A).cpu().numpy()
    pick = top[np.arange(len(l)), ex.argmax(1)]
    res[a] = np.asarray(ocfdiff.official((img[pick].astype('f4'), img[truth].astype('u1'))))
    first = a if first is None else first; u = res[first]
    print(f'{m} {a:8s} expected {ex.max(1).mean():5.1f}, official {res[a].mean():6.2f} | against {first} {(res[a] - u).mean():+.2f} +- {(res[a] - u).std() / len(u)**.5:.2f} | pictures believed {(1 / pr.pow(2).sum(1)).median():.0f} | {time.time() - t0:.0f}s', flush=True)
print('finished')
