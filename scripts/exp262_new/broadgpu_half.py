"""EXP262: broad.py for a rented graphics card: reads the small files of broadprep.py, 24 families of the set in use belong to the base; arms: usual, + all other families at weight .3, 1, 3 per picture.
Fair against near relatives: families made the same way are held out together (strokes out, first strokes, last strokes); every picture whose ink overlaps the true shape by more than cut (.6: another design of the same character, a stroke more or less)
is taken out of all sets; for the check characters more than .5, as nothing made from them may stay. Light font characters stay in the set themselves (what does the broad set cost when the true picture is there?).
usage: broadgpu.py mouse [each=40] [steps=80] [n=16] [seed=0] [full=0] [cut=.6]"""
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
arg = dict(each='40', steps='80', n='16', seed='0', lr='.4', fresh='20', full='0', part='256', cut='.6'); arg.update(q.split('=') for q in sys.argv[2:])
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
ARMS = {'quarter': (1., 1., 3.5, 2), 'half': (1., 1., 3.5, 1), 'all': (1., 1.)}
PART = np.random.default_rng(77).random(len(img))
ink = img.reshape(len(img), -1).mean(1)
M, H, noise = P.shape[1], d['H'], d['noise']
def white(rep): return np.linalg.cholesky(np.linalg.inv((H @ H.T + np.diag(noise**2 / rep)).astype('f8'))).astype('f4')
L20, L5 = white(20), white(5)
WP = {20: P @ L20, 5: P @ L5}
INV = [f for f in fam if f not in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam]
base = np.isin(lab, [fam.index(f) for f in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam])
isnew = np.isin(lab, [fam.index(f) for f in NEW if f in fam]); ok = base.copy(); ok[d['held']] = False                                            # check characters are never candidates
B = img.reshape(len(img), -1); s1 = B.sum(1).astype('f4')
REL = []; SAME = [['strokes out', 'first strokes', 'last strokes'], NEW]
truth, LL, names = [], {a: [] for a in ARMS}, []
def judge(name, ids, q, rep, out, cut=float(arg['cut'])):
    L = L20 if rep == 20 else L5
    W = WP[rep]; e = ((q @ L) @ W.T - .5 * (W**2).sum(1)) / temp
    x = np.concatenate([B[ids].astype('f4') @ B[a:a + 16384].astype('f4').T for a in range(0, len(B), 16384)], 1); iou = x / (s1[ids][:, None] + s1 - x)
    e[iou > cut] = -1e9; REL.append((iou > cut).sum(1))
    o = np.isin(lab, [fam.index(f) for f in out]) if out else np.zeros(len(lab), bool)
    for a, v in ARMS.items():
        lv_ = [np.log(x) if x else -1e9 for x in v[:2]]
        k = np.where(ok & ~o, np.log(w), np.where(~base & ~isnew & ~o, lv_[0], np.where(isnew & ~o, lv_[1], -1e9)))
        if len(v) > 3: k = np.where(base, k, np.where(PART < .5**v[3], k + v[3] * np.log(2.), -1e9))          # only a random part of the added pictures, with the same total weight
        LL[a].append((e * (temp / v[2] if len(v) > 2 else 1.) + k).astype('f4'))
    truth.append(ids); names.extend([name] * len(ids))
sim = lambda i: P[i] + rng.normal(size=(len(i), M)).astype('f4') @ H.T + rng.normal(size=(len(i), M)).astype('f4') * noise / 20**.5
k_ = rng.permutation(len(d['held']))[:2 * each]; h = d['held'][k_]
judge('check characters, measured', h, d['one'][k_], 5, None, .5)
li = (ink > .12) & (ink < .20)
i = rng.choice(np.flatnonzero((lab == 1) & li), each, replace=False); judge('light font characters', i, sim(i), 20, None, 2.)
i = rng.choice(np.flatnonzero((lab == 4) & li), each, replace=False); judge('rare Unicode', i, sim(i), 20, ['rare'])
if '24 families' in fam:
    i = rng.choice(np.flatnonzero((lab == fam.index('24 families')) & li), each, replace=False); judge('24 families (in the usual set)', i, sim(i), 20, None, 2.)
for f in INV:
    i = rng.choice(np.flatnonzero((lab == fam.index(f)) & li), each, replace=False); judge(f, i, sim(i), 20, next((g for g in SAME if f in g), [f]))
truth = np.concatenate(truth); names = np.array(names); REL = np.concatenate(REL); print('near relatives taken out, mean per shape:', {f: round(float(REL[names == f].mean()), 1) for f in dict.fromkeys(names)}, flush=True)
del B
src = (R / 'scripts/exp260_task4/mbr.py').read_text()                              # the drawing step itself, unchanged
FULL = int(arg['full']); FRESH = int(arg['fresh'])
a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:c_].replace("int(arg.get('fresh', 20))", 'FRESH').replace("int(arg.get('full', 0))", 'FULL') + src[c_:e_])
bi = torch.as_tensor(img.astype('u1'), device='cpu')
res = {}
for a in LL:
    l = torch.as_tensor(np.concatenate(LL[a]))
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
    pf = {f: float(pr[:, torch.as_tensor(lab == i)].sum(1).mean()) for i, f in enumerate(fam)}
    print(f'{a}: expected {e1:.1f}, official {res[a].mean():.2f} | belief by family ' + ' '.join(f'{f} {v:.2f}' for f, v in pf.items() if v > .005) + f' | {time.time() - t0:.0f}s', flush=True)
np.savez(R / f'out/broadhalf{"nk" if int(arg.get("nk", 0)) else ""}_{m}_{arg["seed"]}.npz', names=names, truth=truth, **{k.replace(' ', '_'): v for k, v in res.items()})
u = res[list(ARMS)[0]]
for f in dict.fromkeys(names):
    k = names == f
    print(f'   {str(f):28s} {k.sum():3d} first arm {u[k].mean():5.2f} | ' + ' | '.join(f'{a} {(res[a] - u)[k].mean():+5.2f} +- {(res[a] - u)[k].std() / k.sum()**.5:.2f}' for a in list(ARMS)[1:]))
k = ~np.isin(names, ('check characters, measured', 'light font characters', '24 families (in the usual set)'))
print('   all held-out families        ' + ' | '.join(f'{a} {(res[a] - u)[k].mean():+5.2f} +- {(res[a] - u)[k].std() / k.sum()**.5:.2f}' for a in list(ARMS)[1:]) + f' | {time.time() - t0:.0f}s')
