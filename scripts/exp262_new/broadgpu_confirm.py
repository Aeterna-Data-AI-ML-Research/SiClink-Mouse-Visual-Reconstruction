"""EXP262, Dec 27: CONFIRMATION of the final practice set on fresh random shapes (seeds never used before), against the set of the submission of December 26. Rule, fixed before the run (12:24): the new drawings are used for a mouse only if the final setting
beats the submitted one by more than two standard errors on all held-out kinds.
broad.py for a rented graphics card: reads the small files of broadprep.py, 24 families of the set in use belong to the base; arms: usual, + all other families at weight .3, 1, 3 per picture.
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
import fcntl                                                                      # at most two of these programs at a time (about 12 GB each, the machine has 62)
slot = None
while slot is None:
    for i_ in range(4):
        f_ = open(f'/tmp/siclink260/slot{i_}', 'w')
        try: fcntl.flock(f_, fcntl.LOCK_EX | fcntl.LOCK_NB); slot = f_; break
        except OSError: f_.close()
    else: time.sleep(1)
t0 = time.time()
arg = dict(each='40', steps='80', n='16', seed='0', lr='.4', fresh='20', full='0', part='256', cut='.6'); arg.update(q.split('=') for q in sys.argv[2:])
dev, each, steps, n, lr, temp = 'cuda', int(arg['each']), int(arg['steps']), int(arg['n']), float(arg['lr']), 3.5
torch.manual_seed(int(arg['seed'])); rng = np.random.default_rng(int(arg['seed']))
D = T = Path('/tmp/siclink260')
z, d = np.load(D / 'b_img.npz'), dict(np.load(D / f'b_{m}.npz'))
bits = z['bits']; lab, w, fam = z['lab'].astype(int), z['w'].astype('f8'), [str(x) for x in z['fam']]
NEW, DN = ['mixed', 'altered', 'replaced'], ['dense mixed', 'dense altered', 'dense replaced', 'dense strokes out']
ADD = [('poolnk', 'nk', NEW), ('pooldn', 'dn', DN), ('poolpr', 'pr', ['programs'])]; assert int(arg.get('nk', 0))
code = [np.load(D / f'{f}.npz')['code'][2748:] for f, _, _ in ADD]; n0 = len(bits); nt = n0 + sum(map(len, code)); l_ = np.load(D / f'lin_{m}.npz')
img, P, at = np.empty((nt, 64, 64), bool), np.empty((nt, d['P'].shape[1]), 'f4'), n0; P[:n0] = d.pop('P')
for a in range(0, n0, 65536): img[a:min(a + 65536, n0)] = np.unpackbits(bits[a:a + 65536], axis=1).reshape(-1, 64, 64)
del bits
for (f, e, names_), c in zip(ADD, code):
    x = np.load(D / f'{f}.npz')['images']; assert len(x) == len(c) + 2748; img[at:at + len(c)] = x[2748:] >= 128; del x
    x = np.load(D / f'e_{m}_6_{e}.npz')['pred']; assert len(x) == len(c) + 2748
    for a in range(0, len(c), 65536): b = min(a + 65536, len(c)); P[at + a:at + b] = x[2748 + a:2748 + b].astype('f4') @ l_['lin'] + l_['off']
    del x; lab = np.r_[lab, len(fam) + (c - 1 if len(names_) > 1 else 0 * c)]; w = np.r_[w, np.ones(len(c))]; fam += names_; at += len(c)
assert at == nt == len(lab) == len(w) and lab.max() == len(fam) - 1 and np.isfinite(P).all()
ARMS = {'submitted Dec 26': -1, 'final': 0, 'dense same total': 1, 'dense weight 1': 2}
if arg.get('arms') == 'w': ARMS = {'dense weight 1': 2, 'dense weight 2': 3, 'dense weight 4': 4, 'all added kinds x2': 5, 'all added kinds x4': 6}       # arms=w (13:34): is still more weight on the added kinds better?
if arg.get('arms') == 'x': ARMS = {'all added kinds x4': 6, 'x8': 7, 'x16': 8, 'old set off': 9}                 # arms=x (14:01): where does it end for mouse 2?
ink = img.reshape(len(img), -1).mean(1)
M, H, noise = P.shape[1], d['H'], d['noise']
def white(rep): return np.linalg.cholesky(np.linalg.inv((H @ H.T + np.diag(noise**2 / rep)).astype('f8'))).astype('f4')
L20, L5 = white(20), white(5)
WP = {20: P @ L20, 5: P @ L5}
INV = [f for f in fam if f not in DN + ['programs'] and f not in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam]
base = np.isin(lab, [fam.index(f) for f in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam])
isnew = np.isin(lab, [fam.index(f) for f in NEW if f in fam]); ok = base.copy(); ok[d['held']] = False                                            # check characters are never candidates
B = img.reshape(len(img), -1); s1 = B.sum(1).astype('f4')
REL = []; SAME = [['strokes out', 'first strokes', 'last strokes', DN[3]], NEW + DN[:3]]
n_ = {f: (lab == fam.index(f)).sum() for f in fam}; isdn = np.isin(lab, [fam.index(f) for f in DN]); LW = {}
for a, v in ARMS.items():
    x = np.zeros(len(lab))
    if v == -1: x[:] = -1e9                                                         # only the set in use on December 26 (base)
    if v == 0: x[isdn] = -1e9
    if v == 1:
        for f, g in zip(NEW + ['strokes out'], DN): x[np.isin(lab, [fam.index(f), fam.index(g)])] = np.log(n_[f] / (n_[f] + n_[g]))
    if v in (3, 4): x[isdn] = np.log(2. if v == 3 else 4.)
    if v in (5, 6): x[:] = np.log(2. if v == 5 else 4.)                             # LW counts only outside the base
    if v in (7, 8, 9): x[:] = np.log({7: 8., 8: 16., 9: 1.}[v])
    LW[a] = x
print('pictures', n_, flush=True)
truth, LL, names = [], {a: ([], [], []) for a in ARMS}, []; lab_t = torch.as_tensor(lab)
def judge(name, ids, q, rep, out, cut=float(arg['cut'])):
    L = L20 if rep == 20 else L5
    W = WP[rep]; e = ((q @ L) @ W.T - .5 * (W**2).sum(1)) / temp
    x = np.concatenate([B[ids].astype('f4') @ B[a:a + 16384].astype('f4').T for a in range(0, len(B), 16384)], 1); iou = x / (s1[ids][:, None] + s1 - x)
    e[iou > cut] = -1e9; REL.append((iou > cut).sum(1))
    o = np.isin(lab, [fam.index(f) for f in out]) if out else np.zeros(len(lab), bool)
    for a, v in ARMS.items():
        k = np.where(ok & ~o, np.log(w) if v != 9 else -1e9, np.where(~base & ~o, LW[a], -1e9))          # 9: the old set switched off
        pr = torch.softmax(torch.as_tensor(e + k.astype('f4')), 1); I_, T_, F_ = LL[a]; I_.append(torch.multinomial(pr, 1024, replacement=True)); T_.append(pr.argmax(1)); F_.append(torch.zeros(len(pr), len(fam)).index_add_(1, lab_t, pr))
    truth.append(ids); names.extend([name] * len(ids))
sim = lambda i: P[i] + rng.normal(size=(len(i), M)).astype('f4') @ H.T + rng.normal(size=(len(i), M)).astype('f4') * noise / 20**.5
k_ = rng.permutation(len(d['held']))[:int(arg.get('check', 2 * each))]; h = d['held'][k_]                 # check=343: all check characters, real measured responses
for c_ in np.array_split(np.arange(len(h)), max(1, len(h) // 48)): judge('check characters, measured', h[c_], d['one'][k_[c_]], 5, None, .5)
del WP[5]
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
bi = torch.from_numpy(img.view('u1'))
res = {}
for a in LL:
    idx, best_, pf_ = (torch.cat(q) for q in LL[a])
    class St:                                                                       # samples of the belief, on the processor
        shape = (len(idx), 1024); device = torch.device('cpu')
        def __init__(s, ix): s.ix = ix
        def __getitem__(s, i): return bi[s.ix[i]] * 255 if isinstance(i, tuple) else St(s.ix[i])
    s0 = bi[best_].float().to(dev) * .9 + .05
    x, e0, e1 = improve(torch.zeros(len(idx), 1, device=dev), s0, 1., St(idx))
    x = (x * 255).round().byte().cpu().numpy()
    res[a] = ocfdiff.fast(x.astype('f4') / 255, img[truth].astype('u1'))
    pf = {f: float(pf_[:, i].mean()) for i, f in enumerate(fam)}
    print(f'{a}: expected {e1:.1f}, official {res[a].mean():.2f} | belief by family ' + ' '.join(f'{f} {v:.2f}' for f, v in pf.items() if v > .005) + f' | {time.time() - t0:.0f}s', flush=True)
np.savez(R / f'out/confirm{arg.get("arms", "")}{"nk" if int(arg.get("nk", 0)) else ""}_{m}_{arg["seed"]}.npz', names=names, truth=truth, **{k.replace(' ', '_'): v for k, v in res.items()})
u = res[list(ARMS)[0]]
for f in dict.fromkeys(names):
    k = names == f
    print(f'   {str(f):28s} {k.sum():3d} first arm {u[k].mean():5.2f} | ' + ' | '.join(f'{a} {(res[a] - u)[k].mean():+5.2f} +- {(res[a] - u)[k].std() / k.sum()**.5:.2f}' for a in list(ARMS)[1:]))
k = ~np.isin(names, ('check characters, measured', 'light font characters', '24 families (in the usual set)'))
print('   all held-out families        ' + ' | '.join(f'{a} {(res[a] - u)[k].mean():+5.2f} +- {(res[a] - u)[k].std() / k.sum()**.5:.2f}' for a in list(ARMS)[1:]) + f' | {time.time() - t0:.0f}s')
v = res['final' if 'final' in res else list(ARMS)[0]]
for nm, kk in (('check characters, measured', names == 'check characters, measured'), ('all held-out families', k)):
    print(f'   AGAINST FINAL, {nm} ({kk.sum()}): ' + ' | '.join(f'{a} {(res[a] - v)[kk].mean():+5.2f} +- {(res[a] - v)[kk].std() / kk.sum()**.5:.2f}' for a in ARMS if a != ('final' if 'final' in res else list(ARMS)[0])), flush=True)
