"""EXP262: what would made-up combinations bring as a further family of the practice set, IF the new shapes are combinations drawn by a program we do not know? Simulated shapes only (no Task 4 recording is used here).
Truth: pictures of programs3 (parts cut from real characters) or programs / programs2 (whole parts squeezed into boxes). Practice set: the broad set (403,393) alone, with the combinations of the OTHER way of drawing, with both ways (the true picture and close copies struck out).
Stand-in score as errproxy.py: of the 8 most believed pictures the one with the best expected OCF, official scorer.      usage: compproxy.py mouse [each=60] [temp=2.5] [weight=4]"""
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit
from diag import load, D
t0, m = time.time(), sys.argv[1]; arg = dict(each='60', temp='2.5', weight='4', fresh='20', full='0'); arg.update(q.split('=') for q in sys.argv[2:]); each, tp, wt, dev = int(arg['each']), float(arg['temp']), float(arg['weight']), 'mps'
rng = np.random.default_rng(0); torch.manual_seed(0); d = load(m); T = '/tmp/siclink260/'; N = 2748; u = np.load(D / f'up_e/lin_{m}.npz')
XP, XI, XK = [], [], []
for pool, tag, kind in (('poolpg', '_pg', 0), ('poolpg2', '_pg2', 0), ('poolpg3', '_pg3', 1)):
    XP.append((np.load(T + f'e_{m}_6{tag}.npz')['pred'][N:].astype('f4') @ u['lin'] + u['off']) @ d['L']); z = np.load(T + f'{pool}.npz'); XI.append(z['images'][N:] >= 128); XK.append(np.full(len(XI[-1]), kind))
XP, XI, XK = np.concatenate(XP), np.concatenate(XI), np.concatenate(XK); B = XI.reshape(len(XI), -1).astype('f4'); s = B.sum(1); nB = len(d['P'])
i0 = np.flatnonzero(np.load(D / f'strokes_{m}.npz')['W'][:29628] > 0); tr = {'cut parts': rng.choice(np.flatnonzero((XK == 1) & (s > 380) & (s < 900)), each, replace=False), 'whole parts': rng.choice(np.flatnonzero((XK == 0) & (s > 380) & (s < 900)), each, replace=False)}
FULL, FRESH = 0, 20; src = (R / 'scripts/exp260_task4/mbr.py').read_text(); a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:c_].replace("int(arg.get('fresh', 20))", 'FRESH').replace("int(arg.get('full', 0))", 'FULL') + src[c_:e_])
bits = lambda j: np.stack([np.unpackbits(np.asarray(d['bits'][a])).reshape(64, 64) if a < nB else XI[a - nB] for a in j.ravel()]).reshape(*j.shape, 64, 64).astype('f4')
def pickscore(l, truth):
    l = torch.as_tensor(l); pr = torch.softmax(l, 1); top = l.topk(8, 1).indices.numpy(); smp = torch.multinomial(pr, 32, replacement=True).numpy(); ex = np.zeros((len(l), 8)); BT, BS = bits(top), bits(smp)
    with torch.no_grad():
        for i in range(0, len(l), 4): y, c = torch.as_tensor(BS[i:i + 4]).to(dev), torch.as_tensor(BT[i:i + 4]).to(dev); q = c.flatten(0, 1); yy = y[:, None].expand(-1, 8, -1, -1, -1).flatten(0, 1); ex[i:i + 4] = score(q, targets(q, yy)).mean(1).view(-1, 8).cpu().numpy()
    return np.asarray(ocfdiff.official((BT[np.arange(len(l)), ex.argmax(1)], truth.astype('u1')))), float((1 / pr.pow(2).sum(1)).median())
for name, i in tr.items():
    q = XP[i] + rng.normal(size=(len(i), 300)).astype('f4'); eb = np.concatenate([(q @ np.asarray(d['P'][a:a + 50000]).T - .5 * (np.asarray(d['P'][a:a + 50000])**2).sum(1)) for a in range(0, nB, 50000)], 1) / tp
    ex_ = (q @ XP.T - .5 * (XP**2).sum(1)) / tp + np.log(wt); x = B[i] @ B.T; iou = x / (s[i][:, None] + s - x); ex_[iou > .6] = -1e9; own = XK == XK[i[0]]; out = {}
    for arm, e in (('broad set', None), ('+ the other way', np.where(own, -1e9, ex_)), ('+ both ways', ex_)):
        out[arm], b = pickscore((eb if e is None else np.concatenate([eb, e], 1)).astype('f4'), XI[i]); v = out[arm] - out['broad set']; print(f'{m} truth {name:12s} {arm:16s} official {out[arm].mean():5.2f} | {v.mean():+.2f} +- {v.std() / len(v)**.5:.2f} | pictures believed {b:.0f} | {time.time() - t0:.0f}s', flush=True)
