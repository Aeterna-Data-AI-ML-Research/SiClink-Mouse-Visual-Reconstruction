"""EXP267, Dec 28: broadgpu_confirm.py for the Mac (graphics chip 'mps', pictures kept as packed bits so that it fits into 18 GB), ONLY the 343 measured check characters
(real responses of training recordings, 5 repeats; near relatives with ink overlap above .5 are taken out of every set). The simulated held-out kinds are left out: the leaderboard result of
December 27 showed that the real-response test is the better guide. Arms: weights of all added kinds (everything outside the old set: broad families, new kinds, dense stroke pictures, programs).
No Task 4 test recording is read. Same drawing step as mbr.py (source executed unchanged).
usage: confirm_mac.py mouse arms=1,4,8,16,off [steps=60] [n=16] [seed=21] [fresh=10] [full=1] [check=343]      arms: weight per added picture; 'off' = old set switched off; first arm is the reference"""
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
arg = dict(steps='60', n='16', seed='21', lr='.4', fresh='10', full='1', check='343', arms='1,4,8,16,off'); arg.update(q.split('=') for q in sys.argv[2:])
dev, steps, n, lr, temp = 'mps', int(arg['steps']), int(arg['n']), float(arg['lr']), 3.5
torch.manual_seed(int(arg['seed'])); rng = np.random.default_rng(int(arg['seed']))
D = T = Path('/tmp/siclink260'); U = Path('/tmp/siclink262/up_bd')
z, d = np.load(U / 'b_img.npz'), dict(np.load(U / f'b_{m}.npz'))
bits = z['bits']; lab, w, fam = z['lab'].astype(int), z['w'].astype('f8'), [str(x) for x in z['fam']]
NEW, DN = ['mixed', 'altered', 'replaced'], ['dense mixed', 'dense altered', 'dense replaced', 'dense strokes out']
ADD = [('poolnk', 'nk', NEW), ('pooldn', 'dn', DN), ('poolpr', 'pr', ['programs'])]
code = [np.load(D / f'{f}.npz')['code'][2748:] for f, _, _ in ADD]; n0 = len(bits); nt = n0 + sum(map(len, code)); l_ = np.load(U / f'lin_{m}.npz')
BT, P, at = np.empty((nt, 512), 'u1'), np.empty((nt, d['P'].shape[1]), 'f4'), n0; P[:n0] = d.pop('P'); BT[:n0] = bits; del bits
for (f, e, names_), c in zip(ADD, code):
    x = np.load(D / f'{f}.npz')['images']; assert len(x) == len(c) + 2748
    for a in range(0, len(c), 65536): b = min(a + 65536, len(c)); BT[at + a:at + b] = np.packbits((x[2748 + a:2748 + b] >= 128).reshape(b - a, -1), axis=1)
    del x
    x = np.load(D / f'e_{m}_6_{e}.npz')['pred']; assert len(x) == len(c) + 2748, (f, len(x), len(c))
    for a in range(0, len(c), 65536): b = min(a + 65536, len(c)); P[at + a:at + b] = x[2748 + a:2748 + b].astype('f4') @ l_['lin'] + l_['off']
    del x; lab = np.r_[lab, len(fam) + (c - 1 if len(names_) > 1 else 0 * c)]; w = np.r_[w, np.ones(len(c))]; fam += names_; at += len(c)
assert at == nt == len(lab) == len(w) and lab.max() == len(fam) - 1 and np.isfinite(P).all()
unpack = lambda i: np.unpackbits(BT[i], axis=-1)                                  # [..., 4096] 0 / 1
M, H, noise = P.shape[1], d['H'], d['noise']
L5 = np.linalg.cholesky(np.linalg.inv((H @ H.T + np.diag(noise**2 / 5)).astype('f8'))).astype('f4')
for a in range(0, nt, 65536): P[a:a + 65536] = P[a:a + 65536] @ L5              # whitened predictions in place
hw = .5 * (P**2).sum(1)
base = np.isin(lab, [fam.index(f) for f in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam]); ok = base.copy(); ok[d['held']] = False      # check characters are never candidates
n_ = {f: int((lab == fam.index(f)).sum()) for f in fam}; print('pictures', n_, f'| {time.time() - t0:.0f}s', flush=True)
ARMS = arg['arms'].split(','); lab_t = torch.as_tensor(lab)
k_ = rng.permutation(len(d['held']))[:int(arg['check'])]; h = d['held'][k_]; Y = d['one'][k_] @ L5
s1 = np.concatenate([unpack(slice(a, a + 65536)).sum(1) for a in range(0, nt, 65536)]).astype('f4'); Bh = unpack(h).astype('f4')
rel = np.zeros((len(h), nt), bool)                                               # near relatives: ink overlap above .5
for a in range(0, nt, 16384):
    x = Bh @ unpack(slice(a, a + 16384)).astype('f4').T; rel[:, a:a + 16384] = x / (s1[h][:, None] + s1[a:a + 16384] - x) > .5
print(f'near relatives taken out, mean per shape {rel.sum(1).mean():.1f} | {time.time() - t0:.0f}s', flush=True)
LL = {a: ([], [], []) for a in ARMS}
for c_ in np.array_split(np.arange(len(h)), max(1, len(h) // 48)):
    e = (Y[c_] @ P.T - hw) / temp; e[rel[c_]] = -1e9
    for a in ARMS:
        k = np.where(ok, np.log(w) if a != 'off' else -1e9, np.where(~base, 0. if a == 'off' else np.log(float(a)), -1e9))
        pr = torch.softmax(torch.as_tensor(e + k.astype('f4')), 1); I_, T_, F_ = LL[a]; I_.append(torch.multinomial(pr, 1024, replacement=True)); T_.append(pr.argmax(1)); F_.append(torch.zeros(len(pr), len(fam)).index_add_(1, lab_t, pr))
del P, rel, e
truth = unpack(h).reshape(-1, 64, 64)
src = (R / 'scripts/exp260_task4/mbr.py').read_text()                              # the drawing step itself, unchanged
FULL = int(arg['full']); FRESH = int(arg['fresh'])
a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:c_].replace("int(arg.get('fresh', 20))", 'FRESH').replace("int(arg.get('full', 0))", 'FULL') + src[c_:e_])
res = {}
for a in LL:
    idx, best_, pf_ = (torch.cat(q) for q in LL[a])
    class St:                                                                       # samples of the belief, on the processor, unpacked when asked for
        shape = (len(idx), 1024); device = torch.device('cpu')
        def __init__(s, ix): s.ix = ix
        def __getitem__(s, i):
            if not isinstance(i, tuple): return St(s.ix[i])
            j = s.ix[i].numpy(); return torch.from_numpy(unpack(j).reshape(*j.shape, 64, 64)) * 255
    s0 = torch.from_numpy(unpack(best_.numpy()).reshape(-1, 64, 64)).float().to(dev) * .9 + .05
    x, e0, e1 = improve(torch.zeros(len(idx), 1, device=dev), s0, 1., St(idx))
    x = (x * 255).round().byte().cpu().numpy()
    res[a] = ocfdiff.fast(x.astype('f4') / 255, truth.astype('u1'))
    pf = {f: float(pf_[:, i].mean()) for i, f in enumerate(fam)}
    print(f'weight {a}: expected {e1:.1f}, official {res[a].mean():.2f} | belief by family ' + ' '.join(f'{f} {v:.2f}' for f, v in pf.items() if v > .005) + f' | {time.time() - t0:.0f}s', flush=True)
    np.savez(f'/tmp/siclink262/confirm_mac_{m}_{arg["seed"]}.npz', held=h, **{'w' + k: v for k, v in res.items()})
u = res[ARMS[0]]
print(f'AGAINST weight {ARMS[0]} ({len(u)} measured check characters, {m}): ' + ' | '.join(f'{a} {(res[a] - u).mean():+5.2f} +- {(res[a] - u).std() / len(u)**.5:.2f}' for a in ARMS[1:]) + f' | {time.time() - t0:.0f}s', flush=True)
