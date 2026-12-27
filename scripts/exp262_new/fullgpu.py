"""EXP262: the FULL setting of the Task 4 belief (response model + regression + matching networks, broad practice set at weight 1) with 20 trials: old error matrix against the corrected one, several temperatures, with and without the extra evidence.
Judge: 343 check characters no network of any kind has seen (the matching networks and the regression are learned here without them); their pictures and near relatives are out of the candidates. Input files from fullprep.py and broadprep.py.
Drawing as in broadgpu.py (shifts only, one start). Training recordings and open pictures only.
usage: fullgpu.py mouse [each=343] [steps=60] [n=16] [seed=0] [arms=...] [sub=1] [nets=5] [learn=1200]      arms: name of the matrix : temperature : weight of the regression : weight of the networks"""
import sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
R = Path('/workspace/siclink')
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
import ocfdiff, regev
from ocfdiff import PAD, SH, fields, filt, unit
t0, m = time.time(), sys.argv[1]
low = m == 'mice1'                                                                # weights in use: mouse 1 low, mouse 2 full
ev = '.05:.3' if low else '.1:.7'
arg = dict(each='343', steps='60', n='16', seed='0', lr='.4', fresh='20', full='0', part='256', sub='1', nets='5', learn='1200',
           arms=f'Ea:3.5:{ev},Et:3.5:{ev},Et:2.5:{ev},Et:1.7:{ev},Et:2.5:0:0,Ea:2.5:{ev}'); arg.update(q.split('=') for q in sys.argv[2:])
dev, each, steps, n, lr, temp = 'cuda', int(arg['each']), int(arg['steps']), int(arg['n']), float(arg['lr']), 1.
torch.manual_seed(int(arg['seed'])); rng = np.random.default_rng(int(arg['seed']))
D = Path(__import__('os').environ.get('FULLDIR', '/tmp/siclink260'))
z, d, u = np.load(D / 'b_img.npz'), dict(np.load(D / f'b_{m}.npz')), dict(np.load(D / f'full_{m}.npz'))
img = np.unpackbits(z['bits'], axis=1).reshape(-1, 64, 64).astype(bool); lab, w, fam = z['lab'].astype(int), z['w'].astype('f8'), [str(x) for x in z['fam']]
P = d['P'].astype('f4'); N, K, SUB = 2748, 5, int(arg['sub'])
if SUB > 1:
    k = np.r_[np.arange(N), np.arange(N, len(img))[::SUB]]; img, lab, w, P = img[k], lab[k], w[k], P[k]
base = np.isin(lab, [fam.index(f) for f in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam])
held = u['held']; assert (held == d['held']).all(); rest = np.setdiff1d(np.arange(N), held)
lw = np.log(np.where(base, w, 1.).clip(1e-30)).astype('f4'); lw[np.where(base, w, 1.) <= 0] = -1e9; lw[held] = -1e9
pick = rng.permutation(len(held))[:each]; ids, part = held[pick], u['part'][pick]
B = img.reshape(len(img), -1); s1 = B.sum(1).astype('f4')
near = np.concatenate([(lambda x, a: x / (s1[ids][:, None] + s1[a:a + 16384] - x) > .5)(B[ids].astype('f4') @ B[a:a + 16384].astype('f4').T, a) for a in range(0, len(B), 16384)], 1)
del B
print(f'{m}: {len(img)} pictures, {len(ids)} characters, near relatives out {near.sum(1).mean():.0f} each | {time.time() - t0:.0f}s', flush=True)
F_ = lambda a: regev.features(img[a].astype('f4') * 255, dev)
# directions of the picture features, from the training characters without the check characters and every 7th picture of the old practice set
some = np.r_[rest, np.flatnonzero((lab <= 3) & (np.arange(len(lab)) >= N))[::7]]; f0 = F_(some); mu = f0[:len(rest)].mean(0); U = torch.linalg.eigh(torch.cov((f0 - mu).T.double()))[1].flip(1)[:, :300].float(); del f0
G = torch.cat([(F_(np.arange(i, min(i + 2048, len(img)))) - mu) @ U for i in range(0, len(img), 2048)]).cpu()                      # [pictures, 300]
print(f'features ready | {time.time() - t0:.0f}s', flush=True)
# matching networks, as clipfull.py, without the check characters
dim, hid, drop, wd, mix = 256, 1024, .4, .05, .5
src = (R / 'scripts/exp260_task4/clipfull.py').read_text(); exec(src[src.index('class Side('):src.index('z = g(tr_all')])
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
q = g(u['tr'][rest]); q = q - q.mean((0, 1)); C = (q.sum(1).T @ q.sum(1) - torch.einsum('nki,nkj->ij', q, q)) / (len(rest) * K * (K - 1)); V = torch.linalg.eigh((C + C.T) / 2)[1].flip(1)[:, :400]; del q
zt = g(u['tr'][rest]) @ V; c0 = zt.mean((0, 1)); sy = zt.mean(1).std(0).mean(); Y = ((zt - c0) / sy).float(); Yq = ((g(u['full'][pick]) @ V - c0) / sy).float()
Gt = G[rest].to(dev); sx = Gt.std(0).mean(); Gt = Gt / sx * 2; fold = np.random.default_rng(200).permutation(len(rest)) % 5
q_, fair, acc, a7 = 0, 0, [], sorted({float(a.split(':')[3]) for a in arg['arms'].split(',')} - {0.})
Q7 = {b: 0 for b in a7}
for j in range(int(arg['nets'])):
    torch.manual_seed(j); a, b = torch.as_tensor(np.flatnonzero(fold != j), device=dev), torch.as_tensor(np.flatnonzero(fold == j), device=dev)
    net = Match(400, 300).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=wd); y_ = torch.arange(len(a), device=dev); L_n = int(arg['learn'])
    for step in range(L_n):
        for v in opt.param_groups: v['lr'] = .001 * min(1, (step + 1) / 50) * .5 * (1 + np.cos(np.pi * step / L_n))
        r = torch.rand(len(a), K, device=dev); k = torch.randint(1, K + 1, (len(a), 1), device=dev); sel = (r.argsort(1).argsort(1) < k).float()
        yb, gx = (Y[a] * sel[:, :, None]).sum(1) / k, Gt[a]
        if step % 2:
            pm, lam = torch.randperm(len(a), device=dev), torch.rand(len(a), 1, device=dev) * mix; yb, gx = (1 - lam) * yb + lam * yb[pm], (1 - lam) * gx + lam * gx[pm]
        l = net.t.exp() * F.normalize(net.y(yb), dim=1) @ F.normalize(net.x(gx), dim=1).T; loss = (F.cross_entropy(l, y_) + F.cross_entropy(l.T, y_)) / 2
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        yt, yq = (F.normalize(net.y(v), dim=1) * net.t.exp() for v in (Y[b].mean(1), Yq)); l = yt @ F.normalize(net.x(Gt[b]), dim=1).T
        acc.append(float(-F.cross_entropy(l, torch.arange(len(b), device=dev)) + np.log(len(b))) / np.log(2)); o = {v: [] for v in a7}
        for i in range(0, len(G), 8192):
            e = F.normalize(net.x(G[i:i + 8192].to(dev) / sx * 2), dim=1).T; t_, q2 = yt @ e, yq @ e
            for v in a7: o[v].append((v * q2 - (torch.logsumexp(v * t_, 0) - np.log(len(b)))).cpu())
        for v in a7: Q7[v] = Q7[v] + torch.cat(o[v], 1).numpy() / int(arg['nets'])
print(f'networks learned, {np.mean(acc):.2f} bits about left-out characters | {time.time() - t0:.0f}s', flush=True)
# regression, as in post.py
G0 = G[some]; V2 = torch.linalg.eigh(torch.cov((G0 - G0[:len(rest)].mean(0)).T.double()))[1].flip(1)[:, :150]
R7 = {}
for v in sorted({float(a.split(':')[2]) for a in arg['arms'].split(',')} - {0.}):
    o = []
    for i in range(0, len(G), 65536):
        gg = torch.cat([G[:N], G[i:i + 65536]]).to(dev); o.append(regev.evidence(u['Y'], rest, u['y20'][pick], gg, np.arange(N, len(gg)), 'curved', a=v, V=V2.to(dev) if dev == 'cuda' else V2, say=i == 0).cpu().numpy())
    R7[v] = np.concatenate(o, 1)
print(f'regression ready | {time.time() - t0:.0f}s', flush=True)
y20 = u['y20'][pick]


def belief(a):
    k, t, r, q = a.split(':'); o = np.zeros((len(ids), len(P)), 'f4')
    for h in (0, 1):                                                               # every half with the correction measured on the other half
        i = np.flatnonzero(part == h)
        if not len(i): continue
        S = (u['Ea'] if k == 'Ea' else u['Et'][h]) + np.diag(u['noise2'] / 20); L = np.linalg.cholesky(np.linalg.inv(S.astype('f8'))).astype('f4'); W = P @ L
        o[i] = ((y20[i] @ L) @ W.T - .5 * (W**2).sum(1)) / float(t)
    if float(r): o += R7[float(r)]
    if float(q): o += Q7[float(q)]
    o += lw; o[near] = -1e9
    return torch.as_tensor(o)


truth, LL, first = ids, arg['arms'].split(','), None
src = (R / 'scripts/exp260_task4/mbr.py').read_text()                              # the drawing step itself, unchanged
FULL = int(arg['full']); FRESH = int(arg['fresh'])
a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:c_].replace("int(arg.get('fresh', 20))", 'FRESH').replace("int(arg.get('full', 0))", 'FULL') + src[c_:e_])
bi = torch.as_tensor(img.astype('u1'), device='cpu')
res = {}
for a in LL:
    l = belief(a)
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
    first = a if first is None else first; b = res[first]; k2 = (1 / pr.pow(2).sum(1)).median()
    print(f'{m} {a:18s} expected {e1:5.1f}, official {res[a].mean():6.2f} | against the first {(res[a] - b).mean():+.2f} +- {(res[a] - b).std() / len(b)**.5:.2f} | pictures believed {k2:.0f} | {time.time() - t0:.0f}s', flush=True)
    np.savez(R / f'out/full_{m}_{arg["seed"]}.npz', truth=truth, part=part, **{k.replace(':', '_').replace('.', 'p'): v for k, v in res.items()})
print('finished')
