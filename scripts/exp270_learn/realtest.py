"""EXP270, Dec 28 (hosts' FAQ 773616 allows learning from the unlabelled Task 4 recordings): do a FEW set weights learned from the real responses raise the official score?
Two tests, same drawing step as mbr.py (source executed unchanged), plain evidence of the response model at temperature 3.5, the candidate universe of confirm_mac.py
(usual set with its inner weights, broad families, three new kinds, dense stroke set, 149 building programs).
mode=real : the real Task 4 shapes of this mouse whose best candidate leads every clearly different picture (hits.py, /tmp/siclink262/hits_{mouse}.npz); that candidate is taken as the answer and is
            STRUCK OUT of the candidates together with its near relatives (ink overlap > .5), as for every other real shape, whose true picture is in no list. Weights learned from all 300 real responses.
mode=check: the 343 measured check characters (training recordings, 5 repeats, truth known, near relatives out); weights learned from one half of them and used on the other half.
Arms: x1 (entry of Dec 27, mouse 1), x4 (package out9), L5 = one share per set learned by EM (4 free numbers here), L9 = programs split by source file, H5 = half-way between x4 and L5, P9 = x4 with the programs at nine times more.
Rule, written before the run: a learned arm goes into a drawing for the package only if it beats the weights in use by more than two standard errors in mode=real AND the method does not lose more than one in mode=check.
usage: realtest.py mouse mode=real|check [arms=x4,x1,L5,L9,H5,P9] [steps=60] [n=16] [seed=21] [minlead=5]"""
import sys, time
import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import logsumexp
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit
t0, m = time.time(), sys.argv[1]
arg = dict(mode='real', steps='60', n='16', seed='21', lr='.4', fresh='10', full='1', arms='x4,x1,L5,L9,H5,P9', minlead='5'); arg.update(q.split('=') for q in sys.argv[2:])
dev, steps, n, lr, temp, REAL = 'mps', int(arg['steps']), int(arg['n']), float(arg['lr']), 3.5, arg['mode'] == 'real'
torch.manual_seed(int(arg['seed'])); rng = np.random.default_rng(int(arg['seed']))
D = T = Path('/tmp/siclink260'); U = Path('/tmp/siclink262/up_bd')
z, d = np.load(U / 'b_img.npz'), dict(np.load(U / f'b_{m}.npz'))
bits = z['bits']; lab, w, fam = z['lab'].astype(int), z['w'].astype('f8'), [str(x) for x in z['fam']]
ADD = [('poolnk', 'nk'), ('pooldn', 'dn'), ('poolpr', 'pr')]
code = [np.load(D / f'{f}.npz')['code'][2748:] for f, _ in ADD]; n0 = len(bits); nt = n0 + sum(map(len, code)); l_ = np.load(U / f'lin_{m}.npz')
base = np.isin(lab, [fam.index(f) for f in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam])
cut = np.array([1, 17, 56, 80, 115, 150])
grp = np.r_[np.where(base, 0, 1), np.full(len(code[0]), 2), np.full(len(code[1]), 3), 4 + np.searchsorted(cut, code[2], side='right') - 1]      # 0 usual, 1 broad, 2 new kinds, 3 dense, 4..8 programs by source file
GN = ['usual', 'broad', 'new kinds', 'dense'] + [f'programs{i + 1}' for i in range(5)]; assert grp.max() == 8 and grp.min() == 0
inner = np.r_[np.where(base, np.log(w.clip(1e-300)), 0.), np.zeros(nt - n0)]
BT, P, at = np.empty((nt, 512), 'u1'), np.empty((nt, d['P'].shape[1]), 'f4'), n0; P[:n0] = d.pop('P'); BT[:n0] = bits; del bits
for (f, e), c in zip(ADD, code):
    x = np.load(D / f'{f}.npz')['images']; assert len(x) == len(c) + 2748
    for a in range(0, len(c), 65536): b = min(a + 65536, len(c)); BT[at + a:at + b] = np.packbits((x[2748 + a:2748 + b] >= 128).reshape(b - a, -1), axis=1)
    del x
    x = np.load(D / f'e_{m}_6_{e}.npz')['pred']; assert len(x) == len(c) + 2748, (f, len(x), len(c))
    for a in range(0, len(c), 65536): b = min(a + 65536, len(c)); P[at + a:at + b] = x[2748 + a:2748 + b].astype('f4') @ l_['lin'] + l_['off']
    del x; at += len(c)
assert at == nt and np.isfinite(P).all()
unpack = lambda i: np.unpackbits(BT[i], axis=-1)
H, noise = d['H'], d['noise']; rep = 20 if REAL else 5
Lw = np.linalg.cholesky(np.linalg.inv((H @ H.T + np.diag(noise**2 / rep)).astype('f8'))).astype('f4')
for a in range(0, nt, 65536): P[a:a + 65536] = P[a:a + 65536] @ Lw
hw = .5 * (P**2).sum(1)
ok = np.ones(nt, bool); ok[d['held']] = False                                    # the measured check characters are never candidates (as in confirm_mac.py)
if REAL:
    from dec import data
    dd = data(m, 6, '_famb', 300, .5, None, 'oofu'); assert np.allclose(H, dd['H']); Yall = dd['Q'].astype('f4') @ Lw
    hz = np.load(f'/tmp/siclink262/hits_{m}.npz'); k = hz['lead'] >= float(arg['minlead']); sel, truth, lead = hz['shape'][k], (hz['truth'][k] > 0).astype('u1'), hz['lead'][k]
    Bh = truth.reshape(len(sel), -1).astype('f4'); Y = Yall[sel]; halves = [(np.arange(len(Yall)), np.arange(len(sel)))]
else:
    k_ = rng.permutation(len(d['held']))[:343]; h = d['held'][k_]; Yall = d['one'][k_] @ Lw; Y = Yall; truth = unpack(h).reshape(-1, 64, 64); Bh = unpack(h).astype('f4'); lead = np.zeros(len(h))
    p = rng.permutation(len(h)); halves = [(np.sort(p[:len(h) // 2]), np.sort(p[len(h) // 2:])), (np.sort(p[len(h) // 2:]), np.sort(p[:len(h) // 2]))]
s1 = np.concatenate([unpack(slice(a, a + 65536)).sum(1) for a in range(0, nt, 65536)]).astype('f4'); sh = Bh.sum(1)
rel = np.zeros((len(Bh), nt), bool)
for a in range(0, nt, 16384):
    x = Bh @ unpack(slice(a, a + 16384)).astype('f4').T; rel[:, a:a + 16384] = x / (sh[:, None] + s1[a:a + 16384] - x) > .5
print(f'{m} {arg["mode"]}: {nt} candidates, {len(Bh)} shapes scored, near relatives taken out: mean {rel.sum(1).mean():.1f} per shape | {time.time() - t0:.0f}s', flush=True)
# mass of every set per learning shape (for mode=check the truth and its relatives are out there too)
okl = np.where(ok, 0., -1e9); G = 9; Nn = np.array([np.exp(inner[(grp == g) & ok]).sum() for g in range(G)])
M = np.full((len(Yall), G), -np.inf)
for a in range(0, nt, 32768):
    e = (Yall @ P[a:a + 32768].T - hw[a:a + 32768]) / temp + (inner + okl)[a:a + 32768]
    if not REAL: e[rel[:, a:a + 32768]] = -1e9
    for g in np.unique(grp[a:a + 32768]): M[:, g] = np.logaddexp(M[:, g], logsumexp(e[:, grp[a:a + 32768] == g], 1))
M = M - np.log(Nn)
def em(Ms, groups, steps=500):
    """one share per group of sets; inside a group every set keeps its share per picture as under 'all added pictures alike'"""
    gi = np.array(groups); ng = gi.max() + 1; Mg = np.stack([logsumexp(Ms[:, gi == j] + np.log(Nn[gi == j] / Nn[gi == j].sum()), 1) for j in range(ng)], 1); lp = np.full(ng, -np.log(ng))
    for _ in range(steps):
        r = np.exp(Mg + lp - logsumexp(Mg + lp, 1, keepdims=True)); lp = np.log(r.mean(0).clip(1e-4)); lp -= logsumexp(lp)
    return (lp[gi] + np.log(Nn / np.array([Nn[gi == j].sum() for j in gi]))) - np.log(Nn)             # log weight per picture of every set
fixed = lambda f, fp=1.: np.log(np.r_[1., np.full(3, f), np.full(5, f * fp)])                          # weight per added picture; usual set 1
def arm(a, rows):
    if a[0] == 'x': return fixed(float(a[1:]))
    if a == 'P9': return fixed(4., 9.)
    l5 = em(M[rows], [0, 1, 2, 3, 4, 4, 4, 4, 4])
    if a == 'L5': return l5
    if a == 'L9': return em(M[rows], list(range(9)))
    if a == 'H5': x4 = fixed(4.); return .5 * (l5 - logsumexp(l5 + np.log(Nn))) + .5 * (x4 - logsumexp(x4 + np.log(Nn)))
ARMS = arg['arms'].split(','); LW = {}
for a in ARMS:
    LW[a] = [arm(a, tr) for tr, _ in halves]; s = np.exp(LW[a][0] + np.log(Nn)); s /= s.sum(); evd = np.mean([(logsumexp(M[te if not REAL else tr] + l, 1) - logsumexp(l + np.log(Nn))).mean() for l, (tr, te) in zip(LW[a], halves)])
    print(f'arm {a}: shares ' + ' '.join(f'{GN[g]} {v:.3f}' for g, v in enumerate(s)) + f' | evidence per shape {evd:.3f}', flush=True)
LL = {a: ([], [], []) for a in ARMS}; where = np.zeros(len(Y), int)
for i, (_, te) in enumerate(halves): where[te] = i
grp_t = torch.as_tensor(grp)
for c_ in np.array_split(np.arange(len(Y)), max(1, len(Y) // 48)):
    e = (Y[c_] @ P.T - hw) / temp + (inner + okl).astype('f4'); e[rel[c_]] = -1e9
    for a in ARMS:
        k = np.stack([LW[a][where[j]][grp] for j in c_]).astype('f4') if len(halves) > 1 else LW[a][0][grp].astype('f4')
        pr = torch.softmax(torch.as_tensor(e + k), 1); I_, T_, F_ = LL[a]; I_.append(torch.multinomial(pr, 1024, replacement=True)); T_.append(pr.argmax(1)); F_.append(torch.zeros(len(pr), G).index_add_(1, grp_t, pr))
del P, rel, e
src = (R / 'scripts/exp260_task4/mbr.py').read_text()                              # the drawing step itself, unchanged
FULL = int(arg['full']); FRESH = int(arg['fresh'])
a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:c_].replace("int(arg.get('fresh', 20))", 'FRESH').replace("int(arg.get('full', 0))", 'FULL') + src[c_:e_])
res = {}
for a in LL:
    idx, best_, pf_ = (torch.cat(q) for q in LL[a])
    class St:
        shape = (len(idx), 1024); device = torch.device('cpu')
        def __init__(s, ix): s.ix = ix
        def __getitem__(s, i):
            if not isinstance(i, tuple): return St(s.ix[i])
            j = s.ix[i].numpy(); return torch.from_numpy(unpack(j).reshape(*j.shape, 64, 64)) * 255
    s0 = torch.from_numpy(unpack(best_.numpy()).reshape(-1, 64, 64)).float().to(dev) * .9 + .05
    x, e0, e1 = improve(torch.zeros(len(idx), 1, device=dev), s0, 1., St(idx))
    x = (x * 255).round().byte().cpu().numpy()
    res[a] = ocfdiff.fast(x.astype('f4') / 255, truth.astype('u1'))
    print(f'arm {a}: expected {e1:.1f}, official {res[a].mean():.2f} | belief by set ' + ' '.join(f'{GN[g]} {v:.2f}' for g, v in enumerate(pf_.mean(0).tolist())) + f' | {time.time() - t0:.0f}s', flush=True)
    np.savez(f'/tmp/siclink262/realtest_{arg["mode"]}_{m}_{arg["seed"]}.npz', lead=lead, **{'w' + k: v for k, v in res.items()})
u = res[ARMS[0]]
print(f'AGAINST {ARMS[0]} ({len(u)} shapes, {m}, {arg["mode"]}): ' + ' | '.join(f'{a} {(res[a] - u).mean():+5.2f} +- {(res[a] - u).std() / len(u)**.5:.2f}' for a in ARMS[1:]) + f' | {time.time() - t0:.0f}s', flush=True)
if REAL and (lead >= 8).any(): k = lead >= 8; print(f'   lead 8 or more ({int(k.sum())} shapes): ' + ' | '.join(f'{a} {(res[a] - u)[k].mean():+5.2f}' for a in ARMS[1:]) + '   below 8: ' + ' | '.join(f'{a} {(res[a] - u)[~k].mean():+5.2f}' for a in ARMS[1:]))
