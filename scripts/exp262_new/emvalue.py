"""EXP262: what would the hosts' yes be worth (learning from the unlabelled Task 4 recordings which KINDS of shapes they contain)? Simulated shapes only, no Task 4 recording is read here.
300 simulated shapes of one program; practice set = broad set (403,393, its families) + pictures of programs 1 to 5. The weights of all kinds are learned from the 300 simulated shapes by EM (log mean evidence per kind), then the shapes are drawn (stand-in score of compproxy.py, 60 of them).
Arms: broad set alone | + programs, flat weights | + programs, learned weights; each with the true program inside (true picture and close copies out) and with the true program's whole pool left out.     usage: emvalue.py mouse truthpool(pg|pg2|pg3|pg4) [each=60] [temp=2.5]"""
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit
from diag import load, D
t0, m, tp_ = time.time(), sys.argv[1], sys.argv[2]; arg = dict(each='60', temp='2.5'); arg.update(q.split('=') for q in sys.argv[3:]); each, tp, dev = int(arg['each']), float(arg['temp']), 'mps'
rng = np.random.default_rng(0); torch.manual_seed(0); d = load(m); T = '/tmp/siclink260/'; N = 2748; u = np.load(D / f'up_e/lin_{m}.npz'); nB = len(d['P'])
XP, XI, XG, names = [], [], [], [str(x) for x in d['fam']]; nf = len(names)
for tag in ('pg', 'pg2', 'pg3', 'pg4', 'pg5'):
    z = np.load(T + f'pool{tag}.npz'); c = z['code'][N:]; XP.append((np.load(T + f'e_{m}_6_{tag}.npz')['pred'][N:].astype('f4') @ u['lin'] + u['off']) @ d['L']); XI.append(z['images'][N:] >= 128); g = np.unique(c, return_inverse=True)[1]; XG.append(g + len(names)); names += [f'{tag}:{k}' for k in np.unique(c)]
XP, XI, XG = np.concatenate(XP).astype('f4'), np.concatenate(XI), np.concatenate(XG); B = XI.reshape(len(XI), -1).astype('f4'); s = B.sum(1); G = np.r_[np.asarray(d['lab']), XG]; K = len(names); pool = np.array(['broad'] * nf + [n.split(':')[0] for n in names[nf:]]); cnt = np.bincount(G, minlength=K)
FULL, FRESH = 0, 20; src = (R / 'scripts/exp260_task4/mbr.py').read_text(); a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:c_].replace("int(arg.get('fresh', 20))", 'FRESH').replace("int(arg.get('full', 0))", 'FULL') + src[c_:e_])
bits = lambda j: np.stack([np.unpackbits(np.asarray(d['bits'][a])).reshape(64, 64) if a < nB else XI[a - nB] for a in j.ravel()]).reshape(*j.shape, 64, 64).astype('f4')
def pickscore(l, truth):
    l = torch.as_tensor(l); pr = torch.softmax(l, 1); top = l.topk(8, 1).indices.numpy(); smp = torch.multinomial(pr, 32, replacement=True).numpy(); ex = np.zeros((len(l), 8)); BT, BS = bits(top), bits(smp)
    with torch.no_grad():
        for i in range(0, len(l), 4): y, c = torch.as_tensor(BS[i:i + 4]).to(dev), torch.as_tensor(BT[i:i + 4]).to(dev); q = c.flatten(0, 1); yy = y[:, None].expand(-1, 8, -1, -1, -1).flatten(0, 1); ex[i:i + 4] = score(q, targets(q, yy)).mean(1).view(-1, 8).cpu().numpy()
    return np.asarray(ocfdiff.official((BT[np.arange(len(l)), ex.argmax(1)], truth.astype('u1')))), float((1 / pr.pow(2).sum(1)).median())
ok = np.flatnonzero((pool[XG] == tp_) & (s > 380) & (s < 900)); i = rng.choice(ok, 300, replace=False); q = XP[i] + rng.normal(size=(300, 300)).astype('f4')
E = np.concatenate([q @ np.asarray(d['P'][a:a + 50000]).T - .5 * (np.asarray(d['P'][a:a + 50000])**2).sum(1) for a in range(0, nB, 50000)] + [q @ XP.T - .5 * (XP**2).sum(1)], 1) / tp
x = B[i] @ B.T; iou = x / (s[i][:, None] + s - x); E[:, nB:][iou > .6] = -np.inf; print(f'{m} truth {tp_}: 300 simulated shapes, {E.shape[1]} pictures, {K} kinds | {time.time() - t0:.0f}s', flush=True)
mx = E.max(1, keepdims=True); LE = np.stack([np.log(np.exp(E[:, G == k] - mx).sum(1) + 1e-300) - np.log(cnt[k]) for k in range(K)], 1)     # log mean evidence of a kind
def em(use, pull=1.):
    w0 = np.where(use, 1. / use.sum(), 0); p = w0.copy(); l = np.exp(LE - LE.max(1, keepdims=True))
    for _ in range(300): r = p * l; r /= r.sum(1, keepdims=True); p = (r.sum(0) + pull * w0) / (300 + pull)
    return p
base = None; k60 = np.arange(each); lw = lambda p: np.log(np.maximum(p, 1e-12) / cnt)[G]
flat = np.log(np.ones(K))[G].copy(); isB = np.r_[np.ones(nB, bool), np.zeros(len(XP), bool)]
arms = [('broad set alone', np.where(isB, 0, -np.inf))]
for nm, use in (('true program out', pool != tp_), ('true program inside', np.ones(K, bool))): p = em(use); arms += [(f'flat, {nm}', np.where(use[G], np.where(isB, 0, np.log(4)), -np.inf)), (f'learned, {nm}', np.where(use[G], lw(p), -np.inf))]; print('   learned weights, ' + nm + ': broad ' + f'{p[:nf].sum():.2f} ' + ' '.join(f'{t} {p[pool == t].sum():.2f}' for t in ('pg', 'pg2', 'pg3', 'pg4', 'pg5')) + ' | largest ' + ', '.join(f'{names[k]} {p[k]:.2f}' for k in np.argsort(-p)[:4]), flush=True)
for nm, a in arms:
    o, b = pickscore((E[k60] + a).astype('f4').clip(-1e8), XI[i[k60]]); base = o if base is None else base; v = o - base; print(f'   {nm:30s} official {o.mean():5.2f} | {v.mean():+.2f} +- {v.std() / len(v)**.5:.2f} | pictures believed {b:.0f} | {time.time() - t0:.0f}s', flush=True)
print('END')
