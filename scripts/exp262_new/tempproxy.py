"""EXP262: which temperature of the belief is best for shapes whose whole FAMILY is missing in the practice set (as the real ones), against characters whose family is present? Simulated responses at the noise of 20 trials (corrected error), check characters measured (5 trials) apart.
Stand-in without drawing (errproxy.py): of the 10 most believed pictures the one with the best expected OCF (24 samples of the belief), official scorer. Families of the broad set and cut parts (programs3) as truths.   usage: tempproxy.py mouse [each=16]"""
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit
from diag import load, D
t0, m = time.time(), sys.argv[1]; arg = dict(each='16'); arg.update(q.split('=') for q in sys.argv[2:]); each, dev = int(arg['each']), 'mps'; rng = np.random.default_rng(1); torch.manual_seed(1); d = load(m); P, lab, fam, ink = d['P'], d['lab'].copy(), d['fam'], d['ink']; lab[lab == 0] = 1; T = '/tmp/siclink260/'; u = np.load(D / f'up_e/lin_{m}.npz')
FULL, FRESH = 0, 20; src = (R / 'scripts/exp260_task4/mbr.py').read_text(); a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:c_].replace("int(arg.get('fresh', 20))", 'FRESH').replace("int(arg.get('full', 0))", 'FULL') + src[c_:e_])
bits = lambda j: np.unpackbits(np.asarray(d['bits'][j.ravel()]), axis=1).reshape(*j.shape, 64, 64).astype('f4'); li = (ink > .12) & (ink < .20); FAMS = [f for f in fam if f not in ('known', '24 families', 'strokes') and ((lab == fam.index(f)) & li).sum() > 500]; SAME = ['strokes out', 'first strokes', 'last strokes']
E, TR, NM = [], [], []; B2 = None; TEMPS = (1., 2., 3.5, 6.)
def scores(q): return np.concatenate([(q @ np.asarray(P[a:a + 50000]).T - .5 * (np.asarray(P[a:a + 50000])**2).sum(1)) for a in range(0, len(P), 50000)], 1).astype('f4')
z = np.load(T + 'poolpg3.npz')['images'][2748:]; zp = (np.load(T + f'e_{m}_6_pg3.npz')['pred'][2748:].astype('f4') @ u['lin'] + u['off']) @ d['L']; j = rng.choice(np.flatnonzero((z >= 128).mean((1, 2)) < .2), 2 * each, replace=False)
E.append(scores(zp[j] + rng.normal(size=(len(j), 300)).astype('f4'))); TR.append((z[j] >= 128).astype('u1')); NM += ['cut parts (never in the set)'] * len(j)
for f in FAMS:
    i = rng.choice(np.flatnonzero((lab == fam.index(f)) & li), each, replace=False); x = np.asarray(P[np.sort(i)]) + rng.normal(size=(each, 300)).astype('f4'); e = scores(x); t = bits(np.sort(i)).astype('u1'); out = [fam.index(g) for g in (SAME if f in SAME else [f])]
    if f == 'font':                                                      # family present, only the picture itself and close copies struck out
        k = np.argsort(-e, 1)[:, :3000]; b = bits(k).reshape(each, 3000, -1); g = t.reshape(each, -1).astype('f4'); w = np.einsum('ikp,ip->ik', b, g); iou = w / (b.sum(2) + g.sum(1)[:, None] - w); [e.__setitem__((r, k[r][iou[r] > .6]), -1e9) for r in range(each)]
    else: e[:, np.isin(lab, out)] = -1e9
    E.append(e); TR.append(t); NM += [('present: ' if f == 'font' else 'missing: ') + f] * each
E, TR, NM = np.concatenate(E), np.concatenate(TR), np.array(NM); res = {}; print(f'{m}: {len(E)} shapes ready | {time.time() - t0:.0f}s', flush=True)
for tp in TEMPS:
    l = torch.as_tensor(E / tp); pr = torch.softmax(l, 1); top = l.topk(10, 1).indices.numpy(); smp = torch.multinomial(pr, 24, replacement=True).numpy(); ex = np.zeros((len(l), 10)); BT, BS = bits(top), bits(smp)
    with torch.no_grad():
        for i in range(0, len(l), 4): y, c = torch.as_tensor(BS[i:i + 4]).to(dev), torch.as_tensor(BT[i:i + 4]).to(dev); n_ = len(y); q = c.flatten(0, 1); yy = y[:, None].expand(-1, 10, -1, -1, -1).flatten(0, 1); ex[i:i + 4] = score(q, targets(q, yy)).mean(1).view(n_, 10).cpu().numpy()
    res[tp] = np.asarray(ocfdiff.official((BT[np.arange(len(l)), ex.argmax(1)], TR))); mi = np.char.startswith(NM.astype(str), 'missing') | np.char.startswith(NM.astype(str), 'cut')
    v = res[tp] - res[TEMPS[0]]; print(f'{m} temperature {tp:3.1f}: missing families {res[tp][mi].mean():5.2f} ({v[mi].mean():+.2f} +- {v[mi].std() / mi.sum()**.5:.2f}) | family present {res[tp][~mi].mean():5.2f} ({v[~mi].mean():+.2f}) | expected by the model {ex.max(1)[mi].mean():.1f} | pictures believed {float((1 / pr.pow(2).sum(1))[torch.as_tensor(mi)].median()):.0f} | {time.time() - t0:.0f}s', flush=True)
