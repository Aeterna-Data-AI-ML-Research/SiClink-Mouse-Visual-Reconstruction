"""EXP262: is it on average good to put my own made-up combinations (programs 1 to 5, 41,150 pictures) into the practice set, not knowing how the new shapes were made? No Task 4 recording is read.
Truths: check characters with their measured trials (rest shrunk to 20 trials), rare characters, and every program in turn with its own pool LEFT OUT; true picture and close copies always out. Stand-in score of compproxy.py, paired.
usage: mixval.py mouse [each=96] [temp=2.5] [truths=check,rare,pg,pg2,pg3,pg4,pg5] [weights=1,4]"""
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit
from diag import load, D
t0, m = time.time(), sys.argv[1]; arg = dict(each='96', temp='2.5', truths='check,rare,pg,pg2,pg3,pg4,pg5', weights='1,4'); arg.update(q.split('=') for q in sys.argv[2:]); each, tp, dev = int(arg['each']), float(arg['temp']), 'mps'
rng = np.random.default_rng(1); torch.manual_seed(0); d = load(m); T = '/tmp/siclink260/'; N = 2748; u = np.load(D / f'up_e/lin_{m}.npz'); P0 = np.asarray(d['P']); nB = len(P0); n0 = (P0**2).sum(1)
XP, XI, XK = [], [], []; TG = ('pg', 'pg2', 'pg3', 'pg4', 'pg5')
for k, tag in enumerate(TG): z = np.load(T + f'pool{tag}.npz'); XP.append((np.load(T + f'e_{m}_6_{tag}.npz')['pred'][N:].astype('f4') @ u['lin'] + u['off']) @ d['L']); XI.append(z['images'][N:] >= 128); XK.append(np.full(len(XI[-1]), k))
XP, XI, XK = np.concatenate(XP).astype('f4'), np.concatenate(XI), np.concatenate(XK); nX = (XP**2).sum(1); BX = XI.reshape(len(XI), -1).astype('f4'); sX = BX.sum(1); sB = np.asarray(d['ink']) * 4096
FULL, FRESH = 0, 20; src = (R / 'scripts/exp260_task4/mbr.py').read_text(); a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:c_].replace("int(arg.get('fresh', 20))", 'FRESH').replace("int(arg.get('full', 0))", 'FULL') + src[c_:e_])
one = lambda a: np.unpackbits(np.asarray(d['bits'][a])).reshape(64, 64) if a < nB else XI[a - nB]
bits = lambda j: np.stack([one(a) for a in j.ravel()]).reshape(*j.shape, 64, 64).astype('f4')
def pickscore(l, truth):
    l = torch.as_tensor(l); pr = torch.softmax(l, 1); top = l.topk(8, 1).indices.numpy(); smp = torch.multinomial(pr, 32, replacement=True).numpy(); ex = np.zeros((len(l), 8)); BT, BS = bits(top), bits(smp)
    with torch.no_grad():
        for i in range(0, len(l), 4): y, c = torch.as_tensor(BS[i:i + 4]).to(dev), torch.as_tensor(BT[i:i + 4]).to(dev); q = c.flatten(0, 1); yy = y[:, None].expand(-1, 8, -1, -1, -1).flatten(0, 1); ex[i:i + 4] = score(q, targets(q, yy)).mean(1).view(-1, 8).cpu().numpy()
    return np.asarray(ocfdiff.official((BT[np.arange(len(l)), ex.argmax(1)], truth.astype('u1')))), float((1 / pr.pow(2).sum(1)).median())
rare = d['fam'].index('rare'); W = [float(x) for x in arg['weights'].split(',')]
for tr in arg['truths'].split(','):
    if tr == 'check': b, h = np.load(D / f'up_b/b_{m}.npz'), np.load(D / f'up_b/errhalf_{m}.npz'); i = b['held'][h['judge']]; o = b['one'][h['judge']]; j = rng.permutation(len(i))[:each]; i = i[j]; p = b['P'][i].astype('f4'); q = ((p + (o[j] - p) * h['scale']) @ d['L']).astype('f4'); own = -1; cut = .85
    elif tr == 'rare': i = rng.choice(np.flatnonzero((np.asarray(d['lab']) == rare) & (sB > 380) & (sB < 900)), each, replace=False); q = P0[i] + rng.normal(size=(each, 300)).astype('f4'); own = -1; cut = .6
    else: own = TG.index(tr); i = nB + rng.choice(np.flatnonzero((XK == own) & (sX > 380) & (sX < 900)), each, replace=False); q = XP[i - nB] + rng.normal(size=(each, 300)).astype('f4'); cut = .6
    X = np.stack([one(a) for a in i]); f = X.reshape(len(i), -1).astype('f4'); s = f.sum(1); eb = (q @ P0.T - .5 * n0) / tp; ex_ = (q @ XP.T - .5 * nX) / tp
    lo = eb.max(1) - 14                                                                           # overlap only for pictures that matter
    for a in range(len(i)):
        c = np.flatnonzero(eb[a] > lo[a]); y = np.unpackbits(np.asarray(d['bits'][c]), axis=1).astype('f4') @ f[a]; eb[a, c[(y / (s[a] + sB[c] - y) > cut) | (c == i[a])]] = -1e9
    y = f @ BX.T; ex_[y / (s[:, None] + sX - y) > cut] = -1e9; ex_[:, XK == own] = -1e9
    base, b = pickscore(eb.astype('f4'), X); r = f'{m} truth {tr:6s} broad set {base.mean():5.2f} ({b:.0f} believed)'
    for w in W: v, b = pickscore(np.concatenate([eb, ex_ + np.log(w)], 1).astype('f4').clip(-1e8), X); v = v - base; r += f' | + programs x{w:g} {v.mean():+.2f} +- {v.std() / len(v)**.5:.2f} ({b:.0f})'
    print(r + f' | {time.time() - t0:.0f}s', flush=True)
print('END')
