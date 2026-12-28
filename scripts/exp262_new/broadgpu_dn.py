"""EXP265: is a DENSER set of the building programs' pictures worth something? (broadgpu_pr.py with other arms.) The 149 programs have about 250 pictures each in the set in use (poolpr); poolpr2 holds about nine times as many more, made by the same programs.
True shapes: new pictures of the programs (never among the candidates of an arm; pictures whose ink overlaps the truth by more than the cut are taken out of all sets: .6 as for every family, and .85 = near twins may stay), the held-out families,
check characters and font characters as before (what does the denser set cost when the true shape is of another kind?). Simulated responses as in broadgpu.py; the drawing step and the official score unchanged.
Arms = weight per picture of (other broad families, first 250 per program, the further pictures):  '250 each' the set in use | 'none' | 'dense, same share' ten times the pictures at a tenth of the weight | 'dense, weight 1' ten times the share.
usage: broadgpu_dn.py mouse [each=24] [steps=60] [n=16] [seed=0] [check=343]"""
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
arg = dict(each='24', steps='60', n='16', seed='0', lr='.4', fresh='20', full='0', part='256', cut='.6'); arg.update(q.split('=') for q in sys.argv[2:])
dev, each, steps, n, lr, temp = 'cuda', int(arg['each']), int(arg['steps']), int(arg['n']), float(arg['lr']), 3.5
torch.manual_seed(int(arg['seed'])); rng = np.random.default_rng(int(arg['seed']))
D = T = Path('/tmp/siclink260')
z, d = np.load(D / 'b_img.npz'), dict(np.load(D / f'b_{m}.npz'))
img = np.unpackbits(z['bits'], axis=1).reshape(-1, 64, 64).astype(bool); lab, w, fam = z['lab'].astype(int), z['w'].astype('f8'), [str(x) for x in z['fam']]
P, l_, n0 = [d['P'].astype('f4')], np.load(D / f'lin_{m}.npz'), len(lab); img, code = [img], [np.zeros(n0, int)]
for pool, tag in (('poolpr', '_pr'), ('poolpr2', '_pr2')):                          # responses predicted by the half models, as for every other family of this test
    q = np.load(D / f'{pool}.npz'); p = np.load(D / f'e_{m}_6{tag}.npz')['pred']; assert len(p) == len(q['code'])
    P.append(np.concatenate([p[i:i + 32768].astype('f4') @ l_['lin'] + l_['off'] for i in range(2748, len(p), 32768)])); img.append(q['images'][2748:] >= 128); code.append(q['code'][2748:].astype(int))
n1, n2 = len(code[1]), len(code[2]); P, img, code = np.concatenate(P), np.concatenate(img), np.concatenate(code)
old = np.r_[np.zeros(n0, bool), np.ones(n1, bool), np.zeros(n2, bool)]; new = np.r_[np.zeros(n0 + n1, bool), np.ones(n2, bool)]
lab = np.r_[lab, np.full(n1 + n2, len(fam))]; w = np.r_[w, np.ones(n1 + n2)]; fam += ['programs']
print(f'{m}: {n0} pictures of the test so far, programs {n1} + {n2} further | {time.time() - t0:.0f}s', flush=True)
ARMS = {'250 each': (1., 1., 0), 'none': (1., 0, 0), 'dense, same share': (1., n1 / (n1 + n2), n1 / (n1 + n2)), 'dense, weight 1': (1., 1., 1.)}
if arg.get('arms') == 'share': ARMS = {'250 each': (1., 1., 0), '250 each, share of dense weight 1': (1., (n1 + n2) / n1, 0)}       # arms=share: the larger share without the further pictures (is it the pictures or the share?)
ink = img.reshape(len(img), -1).mean(1)
M, H, noise = P.shape[1], d['H'], d['noise']
def white(rep): return np.linalg.cholesky(np.linalg.inv((H @ H.T + np.diag(noise**2 / rep)).astype('f8'))).astype('f4')
L20, L5 = white(20), white(5)
BASE = ('known', 'font', 'halves', 'strokes', 'rare', '24 families')
INV = [f for f in fam if f not in BASE + ('programs',)]
base = np.isin(lab, [fam.index(f) for f in BASE if f in fam]); prog = old | new; ok = base.copy(); ok[d['held']] = False       # check characters are never candidates
B = img.reshape(len(img), -1); s1 = B.sum(1).astype('f4')
REL = []; SAME = [['strokes out', 'first strokes', 'last strokes']]
truth, E, OUT, names = [], [], [], []
def judge(name, ids, q, rep, out, cut=float(arg['cut'])):
    L = L20 if rep == 20 else L5; e = np.empty((len(ids), len(P)), 'f4'); ql = q @ L
    for a in range(0, len(P), 131072): W = P[a:a + 131072] @ L; e[:, a:a + 131072] = (ql @ W.T - .5 * (W**2).sum(1)) / temp
    x = np.concatenate([B[ids].astype('f4') @ B[a:a + 16384].astype('f4').T for a in range(0, len(B), 16384)], 1); iou = x / (s1[ids][:, None] + s1 - x)
    e[iou > cut] = -1e9; REL.append((iou > cut).sum(1))
    E.append(e); OUT.append(np.isin(lab, [fam.index(f) for f in out]) if out else np.zeros(len(lab), bool)); truth.append(ids); names.extend([name] * len(ids))
def prior(v, o):
    lv_ = [np.log(x) if x else -1e9 for x in v]
    return np.where(ok & ~o, np.log(w), np.where(~base & ~prog & ~o, lv_[0], np.where(old & ~o, lv_[1], np.where(new & ~o, lv_[2], -1e9)))).astype('f4')
sim = lambda i: P[i] + rng.normal(size=(len(i), M)).astype('f4') @ H.T + rng.normal(size=(len(i), M)).astype('f4') * noise / 20**.5
k_ = rng.permutation(len(d['held']))[:int(arg.get('check', 2 * each))]; h = d['held'][k_]              # check=343: all measured check characters; h = d['held'][k_]
judge('check characters, measured', h, d['one'][k_], 5, None, .5)
li = (ink > .12) & (ink < .20)
i = rng.choice(np.flatnonzero((lab == 1) & li), each, replace=False); judge('light font characters', i, sim(i), 20, None, 2.)
i = rng.choice(np.flatnonzero((lab == 4) & li), each, replace=False); judge('rare Unicode', i, sim(i), 20, ['rare'])
if '24 families' in fam:
    i = rng.choice(np.flatnonzero((lab == fam.index('24 families')) & li), each, replace=False); judge('24 families (in the usual set)', i, sim(i), 20, None, 2.)
for f in INV:
    i = rng.choice(np.flatnonzero((lab == fam.index(f)) & li), each, replace=False); judge(f, i, sim(i), 20, next((g for g in SAME if f in g), [f]))
i = rng.choice(np.flatnonzero(new & li), 6 * each, replace=False); q = sim(i)                                                   # the same shapes and responses under both cuts
judge('program shapes', i, q, 20, None); judge('program shapes, near twins stay', i, q, 20, None, .85)
truth = np.concatenate(truth); names = np.array(names); REL = np.concatenate(REL); print('near relatives taken out, mean per shape:', {f: round(float(REL[names == f].mean()), 1) for f in dict.fromkeys(names)}, flush=True)
del B
src = (R / 'scripts/exp260_task4/mbr.py').read_text()                              # the drawing step itself, unchanged
FULL = int(arg['full']); FRESH = int(arg['fresh'])
a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:c_].replace("int(arg.get('fresh', 20))", 'FRESH').replace("int(arg.get('full', 0))", 'FULL') + src[c_:e_])
bi = torch.as_tensor(img.astype('u1'), device='cpu')
res = {}
def decode(l, tr):
    l = torch.as_tensor(l); pr = torch.softmax(l, 1); idx = torch.multinomial(pr, 1024, replacement=True)
    class St:                                                                       # samples of the belief, on the processor
        shape = (len(l), 1024); device = torch.device('cpu')
        def __init__(s, ix): s.ix = ix
        def __getitem__(s, i): return bi[s.ix[i]] * 255 if isinstance(i, tuple) else St(s.ix[i])
    s0 = bi[l.argmax(1)].float().to(dev) * .9 + .05
    x, e0, e1 = improve(torch.zeros(len(l), 1, device=dev), s0, 1., St(idx))
    x = (x * 255).round().byte().cpu().numpy()
    return ocfdiff.fast(x.astype('f4') / 255, img[tr].astype('u1')), e1, pr
for a, v in ARMS.items():
    res[a], e1, pr = decode(np.concatenate([e + prior(v, o) for e, o in zip(E, OUT)]), truth)
    pf = {'programs, first 250': float(pr[:, torch.as_tensor(old)].sum(1).mean()), 'programs, further': float(pr[:, torch.as_tensor(new)].sum(1).mean())}
    print(f'{a}: expected {e1:.1f}, official {res[a].mean():.2f} | belief ' + ' '.join(f'{f} {v_:.2f}' for f, v_ in pf.items()) + f' | {time.time() - t0:.0f}s', flush=True)
    del pr
if arg.get('arms') != 'share':
    # Does LEARNING the weights of the kinds from unlabelled responses work at all? Tried where the truth is known: the measured check characters (real responses of training characters, five repeats). One factor per kind (family, or program),
    # learned by EM from the responses of one half of the check characters and used for the other half; start = the set in use. If this loses here, the same step on the Task 4 responses cannot be trusted.
    nc = len(truth[names == 'check characters, measured']); e = torch.as_tensor(E[0]); p0 = torch.as_tensor(prior(ARMS['250 each'], OUT[0])); kd = np.where(old, len(fam) + code, lab); uk, ki = np.unique(kd, return_inverse=True); ki = torch.as_tensor(ki)
    def em(rows, it=200):
        f = torch.zeros(len(uk))
        for _ in range(it):
            r = torch.softmax(e[rows] + p0 + f[ki], 1); got = torch.zeros(len(uk), dtype=torch.float64).index_add_(0, ki, r.sum(0).double()) / len(rows)
            now = torch.zeros(len(uk), dtype=torch.float64).index_add_(0, ki, torch.softmax(p0 + f[ki], 0).double())
            f = (f + torch.log(got.clamp_min(1e-12) / now.clamp_min(1e-30)).float()).clamp(-30, 30)
        return f
    hf = rng.permutation(nc); A_, B_ = np.sort(hf[:nc // 2]), np.sort(hf[nc // 2:]); fl = torch.zeros(nc, len(kd)); ev = lambda rows, f: (torch.logsumexp(e[rows] + p0 + f[ki], 1) - torch.logsumexp(p0 + f[ki], 0)).mean().item()
    for tr_, te_ in ((A_, B_), (B_, A_)):
        f = em(tr_); fl[te_] = f[ki]; sh = torch.zeros(len(uk), dtype=torch.float64).index_add_(0, ki, torch.softmax(p0 + f[ki], 0).double()); sh0 = torch.zeros(len(uk), dtype=torch.float64).index_add_(0, ki, torch.softmax(p0, 0).double())
        top = torch.argsort(sh, descending=True)[:8]
        print(f'learned on {len(tr_)} check characters: evidence per shape of the other half {ev(te_, torch.zeros(len(uk))):.2f} -> {ev(te_, f):.2f} | share of the prior, before -> learned: ' + ', '.join(f'{fam[uk[j]] if uk[j] < len(fam) else "program " + str(uk[j] - len(fam))} {sh0[j]:.3f} -> {sh[j]:.3f}' for j in top.tolist()), flush=True)
    res['learned weights'] = res['250 each'].copy(); res['learned weights'][:nc], e1, pr = decode((e + p0 + fl).numpy(), truth[:nc])
    print(f'learned weights (check characters only): expected {e1:.1f}, official {res["learned weights"][:nc].mean():.2f} against {res["250 each"][:nc].mean():.2f}, difference {(res["learned weights"][:nc] - res["250 each"][:nc]).mean():+.2f} +- {(res["learned weights"][:nc] - res["250 each"][:nc]).std() / nc**.5:.2f} | {time.time() - t0:.0f}s', flush=True)
    del e, fl, pr
np.savez(R / f'out/dense{arg.get("arms", "")}_{m}_{arg["seed"]}.npz', names=names, truth=truth, **{k.replace(' ', '_').replace(',', ''): v for k, v in res.items()})
u = res[list(ARMS)[0]]
for f in dict.fromkeys(names):
    k = names == f
    print(f'   {str(f):32s} {k.sum():3d} first arm {u[k].mean():5.2f} | ' + ' | '.join(f'{a} {(res[a] - u)[k].mean():+5.2f} +- {(res[a] - u)[k].std() / k.sum()**.5:.2f}' for a in list(res)[1:]))
k = ~np.isin(names, ('check characters, measured', 'light font characters', '24 families (in the usual set)', 'program shapes', 'program shapes, near twins stay'))
print('   all held-out families            ' + ' | '.join(f'{a} {(res[a] - u)[k].mean():+5.2f} +- {(res[a] - u)[k].std() / k.sum()**.5:.2f}' for a in list(res)[1:]) + f' | {time.time() - t0:.0f}s')
