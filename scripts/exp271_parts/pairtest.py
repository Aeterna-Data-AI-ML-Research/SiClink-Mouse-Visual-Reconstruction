"""EXP271, Dec 29: does a pool of PAIRS OF FONT-CUT HALVES chosen with part shares learned from the unlabelled Task 4 recordings (partem.py, mkpool.py) raise the official score?
The test bench of exp270_learn/realtest.py (same universe, same drawing step executed unchanged from mbr.py, temperature 3.5), with the pair pool as one more set (weight alike per picture, share of the prior = the arm's number).
mode=real : the real shapes of this mouse with a believed answer (hits.py). In the old sets the answer and its near relatives (ink overlap > .5) are STRUCK OUT, as for every real shape whose picture is in no list.
            Arms: x4 = weights in use; x4T = the same with the answer left in (what a list that holds the answer gives); spNN = pair pool at NN% of the prior, nothing struck in it (does the method find the answer by itself?);
            ssNN = the same with the answer's near relatives struck in the pair pool too (what the pool is worth when the answer is NOT in it); tpNN = pair pool and the answer left in.
mode=check: the 343 measured check characters (5 repeats, truth known); own picture and near relatives struck everywhere. Cost of the pool for shapes that are not such pairs.
mode=sim  : (EXP273) nc simulated shapes whose true picture is a picture of the pool (20 repeats, model error and noise); the true picture is struck everywhere. What the pool is worth for shapes of its own kind.
Rule, written before the run: the pool goes into a drawing for a package only if spNN beats x4 by more than two standard errors in mode=real, ssNN does not lose more than one there, and mode=check does not lose more than one.
prior=stock (default): every pair picture carries its learned share as prior and NN% is the prior that a shape is such a pair at all; prior=flat: the pool's pictures share NN% alike (first run of Dec 29; far too generous,
because the pool holds each shape's 1,000 best of 11.4 million pairs, picked with the same recording).
usage: pairtest.py mouse mode=real|check [arms=x4,x4T,sp10,sp30,sp60,ss30,tp30] [steps=60] [seed=21] [minlead=5] [pool=poolsp:sp] [prior=stock|flat] [pi=shares.npz] [tag=] [top=partem_top file, for arms like sp30k200] [nc=343 check characters, fewer for a quicker run] [gate=only: write the gate numbers (pairgate_*.npz) and stop before the drawing]"""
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
arg = dict(mode='real', steps='60', n='16', seed='21', lr='.4', fresh='10', full='1', arms='x4,x4T,sp10,sp30,sp60,ss30,tp30', minlead='5', pool='poolsp:sp', prior='stock', pi='', tag='', top='', nc='343', gate='', pick=''); arg.update(q.split('=') for q in sys.argv[2:])
dev, steps, n, lr, temp, REAL = 'cuda' if torch.cuda.is_available() else 'mps', int(arg['steps']), int(arg['n']), float(arg['lr']), 3.5, arg['mode'] == 'real'
torch.manual_seed(int(arg['seed'])); rng = np.random.default_rng(int(arg['seed']))
D = T = Path('/tmp/siclink260'); U = Path('/tmp/siclink262/up_bd')
z, d = np.load(U / 'b_img.npz'), dict(np.load(U / f'b_{m}.npz'))
bits = z['bits']; lab, w, fam = z['lab'].astype(int), z['w'].astype('f8'), [str(x) for x in z['fam']]
ADD = [('poolnk', 'nk'), ('pooldn', 'dn'), ('poolpr', 'pr'), tuple(arg['pool'].split(':'))]
code = [np.load(D / f'{f}.npz')['code'][2748:] for f, _ in ADD]; n0 = len(bits); nt = n0 + sum(map(len, code)); l_ = np.load(U / f'lin_{m}.npz')
base = np.isin(lab, [fam.index(f) for f in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam])
cut = np.array([1, 17, 56, 80, 115, 150])
grp = np.r_[np.where(base, 0, 1), np.full(len(code[0]), 2), np.full(len(code[1]), 3), 4 + np.searchsorted(cut, code[2], side='right') - 1, np.full(len(code[3]), 9)]      # 0 usual, 1 broad, 2 new kinds, 3 dense, 4..8 programs by source file, 9 pairs of halves
GN = ['usual', 'broad', 'new kinds', 'dense'] + [f'programs{i + 1}' for i in range(5)] + ['pairs']; assert grp.max() == 9 and grp.min() == 0
inner = np.r_[np.where(base, np.log(w.clip(1e-300)), 0.), np.zeros(nt - n0)]
STOCK = arg['prior'] == 'stock'
if STOCK:                                                              # prior of a pair picture = its share in the pair space: layout share x share of its first half x share of its second half,
    zp = np.load(arg['pi'] or f'/tmp/siclink262/partem_real_{"mice2" if m == "mice1" else "mice1"}.npz')      # learned by partem.py from the OTHER mouse's shapes (out of sample); the shares of all 11.4 million pairs sum to 1
    zi = np.load(R / 'runs/exp262/cloud17/hv_index.npz'); side = zi['side']; zq = np.load(D / f'{ADD[3][0]}.npz'); pa_, pb_ = zq['a'], zq['b']; q_ = side[pa_] // 2
    assert len(pa_) == len(code[3]) and (side[pa_] % 2 == 0).all() and (side[pb_] == side[pa_] + 1).all()
    pos = np.zeros(len(side), int)
    for k_ in range(4): pos[side == k_] = np.arange((side == k_).sum())
    lpi = zp['rho'][q_] + np.where(q_ == 0, zp['a0'][pos[pa_] % len(zp['a0'])], zp['a1'][pos[pa_] % len(zp['a1'])]) + np.where(q_ == 0, zp['b0'][pos[pb_] % len(zp['b0'])], zp['b1'][pos[pb_] % len(zp['b1'])])
    inner[nt - len(code[3]):] = lpi; print(f'pair pool: {len(lpi)} pictures hold {np.exp(lpi).sum():.3f} of the prior of the pair space; log share per picture: median {np.median(lpi):.1f}, largest {lpi.max():.1f}', flush=True)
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
H, noise = d['H'], d['noise']; SIM = arg['mode'] == 'sim'; rep = 5 if arg['mode'] == 'check' else 20
Lw = np.linalg.cholesky(np.linalg.inv((H @ H.T + np.diag(noise**2 / rep)).astype('f8'))).astype('f4')
for a in range(0, nt, 65536): P[a:a + 65536] = P[a:a + 65536] @ Lw
hw = .5 * (P**2).sum(1)
ok = np.ones(nt, bool); ok[d['held']] = False                                    # the measured check characters are never candidates (as in confirm_mac.py)
if REAL:
    from dec import data
    dd = data(m, 6, '_famb', 300, .5, None, 'oofu'); assert np.allclose(H, dd['H']); Yall = dd['Q'].astype('f4') @ Lw
    hz = np.load(f'/tmp/siclink262/hits_{m}.npz'); k = hz['lead'] >= float(arg['minlead']); sel, truth, lead = hz['shape'][k], (hz['truth'][k] > 0).astype('u1'), hz['lead'][k]
    Bh = truth.reshape(len(sel), -1).astype('f4'); Y = Yall[sel]; halves = [(np.arange(len(Yall)), np.arange(len(sel)))]
elif SIM:                                                              # EXP273, mode=sim: SIMULATED shapes whose true picture is a picture of the pool: response = prediction + model error + noise of 20 repeats
    h = nt - len(code[3]) + np.sort(rng.choice(len(code[3]), int(arg['nc']), replace=False)); Y = Yall = P[h] + rng.normal(size=(len(h), P.shape[1])).astype('f4')      # (unit normal in this turned space); the true picture itself is struck
    truth = unpack(h).reshape(-1, 64, 64); Bh = unpack(h).astype('f4'); lead = np.zeros(len(h)); halves = []      # everywhere, its near relatives in the old sets (sp) or everywhere (ss)
else:
    k_ = np.load(arg['pick']) if arg['pick'] else rng.permutation(len(d['held']))[:int(arg['nc'])]; h = d['held'][k_]      # pick=file.npy (EXP273): these check characters (positions in the list of 343); Yall = d['one'][k_] @ Lw; Y = Yall; truth = unpack(h).reshape(-1, 64, 64); Bh = unpack(h).astype('f4'); lead = np.zeros(len(h))
    p = rng.permutation(len(h)); halves = [(np.sort(p[:len(h) // 2]), np.sort(p[len(h) // 2:])), (np.sort(p[len(h) // 2:]), np.sort(p[:len(h) // 2]))]
s1 = np.concatenate([unpack(slice(a, a + 65536)).sum(1) for a in range(0, nt, 65536)]).astype('f4'); sh = Bh.sum(1)
rel = np.zeros((len(Bh), nt), bool)
for a in range(0, nt, 16384):
    x = Bh @ unpack(slice(a, a + 16384)).astype('f4').T; rel[:, a:a + 16384] = x / (sh[:, None] + s1[a:a + 16384] - x) > .5
print(f'{m} {arg["mode"]}: {nt} candidates, {len(Bh)} shapes scored, near relatives taken out: mean {rel.sum(1).mean():.1f} per shape | {time.time() - t0:.0f}s', flush=True)
okl = np.where(ok, 0., -1e9); G = 10; Nn = np.array([np.exp(inner[(grp == g) & ok]).sum() for g in range(G)])
x4 = np.log(np.r_[1., np.full(8, 4.)])
def arm(a):
    """log weight per picture of every set, and which candidates are struck: 0 none, 1 the old sets, 2 all"""
    if a in ('x4', 'x4T'): return np.r_[x4, -1e9], 0 if a == 'x4T' else 1, 0
    a, _, kk = a.partition('k'); lam = float(a[2:]) / 100              # spNNkK: only pair pictures among the first K pairs of one of the scored shapes | tpNN: pair pool at NN% and the answer left in the old sets (which of the two does the recording prefer?)
    return np.r_[x4, np.log(lam / (1 - lam) * (Nn[:9] * np.exp(x4)).sum() / (1. if STOCK else Nn[9]))], {'sp': 1, 'ss': 2, 'tp': 0}[a[:2]], int(kk) if kk else 0      # stock: NN% is the prior that a shape is a pair of halves at all; flat: the pool's pictures share NN% alike
ARMS = arg['arms'].split(','); LW = {a: arm(a) for a in ARMS}
old = torch.as_tensor(grp != 9)
LL = {a: ([], [], []) for a in ARMS}
rank = np.full(len(code[3]), 10**6)                                    # best place of every pool picture in the pair lists of the scored shapes (partem.py ... topk=)
if REAL and arg['top']:
    tp_ = np.load(arg['top']); Hh = np.load('/tmp/siclink262/up_e/hv_0.npz')['images'][2748:2748 + 9511] >= 128
    where_ = {BT[nt - len(rank) + i].tobytes(): i for i in range(len(rank))}
    for s_ in sel:
        for r_, (a1, b1) in enumerate(zip(tp_['a'][s_], tp_['b'][s_])):
            i = where_.get(np.packbits((Hh[a1] | Hh[b1]).ravel()).tobytes())
            if i is not None: rank[i] = min(rank[i], r_)
    del Hh; print(f'pool pictures in a list of a scored shape: {int((rank < 10**6).sum())} of {len(rank)}', flush=True)
raw_o, raw_p, arg_o, arg_p = [], [], [], []
g1, g2 = [], []                                                         # the gate: best pair picture minus best old candidate, plain fit, relatives struck in the old sets (g1) or everywhere (g2)
grp_t = torch.as_tensor(grp)
for c_ in np.array_split(np.arange(len(Y)), max(1, len(Y) // 32)):
    raw = Y[c_] @ P.T - hw + okl.astype('f4'); npool = len(code[3])
    if SIM: raw[np.arange(len(c_)), h[c_]] = -1e9       # plain fit (no temperature, no prior): best old candidate against best pair picture, nothing struck
    raw_o.append(raw[:, :nt - npool].max(1)); arg_o.append(raw[:, :nt - npool].argmax(1)); raw_p.append(raw[:, nt - npool:].max(1)); arg_p.append(raw[:, nt - npool:].argmax(1) + nt - npool)
    ro = np.where(rel[c_][:, :nt - npool], -1e9, raw[:, :nt - npool]).max(1); g1.append(raw[:, nt - npool:].max(1) - ro); g2.append(np.where(rel[c_][:, nt - npool:], -1e9, raw[:, nt - npool:]).max(1) - ro); del ro
    e = torch.as_tensor(raw / temp + inner.astype('f4')); del raw; rl = torch.as_tensor(rel[c_])
    for a in ARMS:
        lw, strike, kk = LW[a]
        e2 = e + torch.as_tensor(lw[grp].astype('f4'))
        if kk: e2[:, nt - len(rank):][:, torch.as_tensor(rank >= kk)] = -1e9
        if strike: e2[rl & old if strike == 1 else rl] = -1e9
        pr = torch.softmax(e2, 1); I_, T_, F_ = LL[a]; I_.append(torch.multinomial(pr, 1024, replacement=True)); T_.append(pr.argmax(1)); F_.append(torch.zeros(len(pr), G).index_add_(1, grp_t, pr))
    del e2, pr
del P, e
raw_o, raw_p, arg_o, arg_p = (np.concatenate(x) for x in (raw_o, raw_p, arg_o, arg_p))
g1, g2 = np.concatenate(g1), np.concatenate(g2)
np.savez(f'/tmp/siclink262/pairgate_{arg["mode"]}_{m}_{arg["seed"]}{arg["tag"]}.npz', g1=g1, g2=g2, lead=lead)
print(f'gate (pair minus old, relatives struck in the old sets): mean {g1.mean():+.1f}, above 0 in {np.mean(g1 > 0):.0%}, above 2 in {np.mean(g1 > 2):.0%}, above 5 in {np.mean(g1 > 5):.0%}, above 10 in {np.mean(g1 > 10):.0%}', flush=True)
if arg['gate'] == 'only': sys.exit()
ovl = lambda i: (lambda x: x / (Bh.sum(1) + unpack(i).sum(1) - x))((Bh * unpack(i)).sum(1))
ov_o, ov_p = ovl(arg_o), ovl(arg_p)
print(f'plain fit, best pair picture minus best old candidate (nats, nothing struck): mean {np.mean(raw_p - raw_o):+.1f}, above 0 in {np.mean(raw_p > raw_o):.0%}, above +5 in {np.mean(raw_p > raw_o + 5):.0%}; best old candidate is the answer or a relative in {np.mean(ov_o > .5):.0%}, best pair picture in {np.mean(ov_p > .5):.0%}', flush=True)
if REAL:
    print('   per shape (number, pair minus old, overlap of the best old / best pair picture with the believed answer): ' + ' '.join(f'{sel[j]}:{raw_p[j] - raw_o[j]:+.0f}/{ov_o[j]:.2f}/{ov_p[j]:.2f}' for j in range(len(sel))), flush=True)
src = (R / 'scripts/exp260_task4/mbr.py').read_text()                              # the drawing step itself, unchanged
FULL = int(arg['full']); FRESH = int(arg['fresh'])
a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:c_].replace("int(arg.get('fresh', 20))", 'FRESH').replace("int(arg.get('full', 0))", 'FULL') + src[c_:e_])
res, pics, hit = {}, {}, {}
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
    x = (x * 255).round().byte().cpu().numpy(); pics[a] = x; hit[a] = rel[np.arange(len(best_)), best_.numpy()].mean()
    res[a] = ocfdiff.fast(x.astype('f4') / 255, truth.astype('u1'))
    print(f'arm {a}: expected {e1:.1f}, official {res[a].mean():.2f} | best candidate is the answer or a near relative in {hit[a]:.0%} | belief by set ' + ' '.join(f'{GN[g]} {v:.2f}' for g, v in enumerate(pf_.mean(0).tolist())) + f' | {time.time() - t0:.0f}s', flush=True)
    np.savez(f'/tmp/siclink262/pairtest_{arg["mode"]}_{m}_{arg["seed"]}{arg["tag"]}.npz', lead=lead, h=(sel if REAL else h), **{'w' + k: v for k, v in res.items()}, **{'x' + k: v for k, v in pics.items()})
u = res[ARMS[0]]
print(f'AGAINST {ARMS[0]} ({len(u)} shapes, {m}, {arg["mode"]}): ' + ' | '.join(f'{a} {(res[a] - u).mean():+5.2f} +- {(res[a] - u).std() / len(u)**.5:.2f}' for a in ARMS[1:]) + f' | {time.time() - t0:.0f}s', flush=True)
if REAL:
    print('per shape (number, lead of the answer): ' + ' '.join(ARMS))
    for j in range(len(u)): print(f'   {sel[j]:3d} {lead[j]:5.1f}: ' + ' '.join(f'{res[a][j]:5.1f}' for a in ARMS))
