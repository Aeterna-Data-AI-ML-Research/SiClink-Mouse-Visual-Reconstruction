"""EXP262: does a BROADER practice set help shapes of a sort nobody thought of? Known characters cannot answer this. Here whole families are held out: shapes of family X with simulated responses (response model + its honest errors + noise of 20 repeats)
are drawn with (a) the usual set (practice set + rare Unicode) and (b, c) the usual set + all OTHER invented families at weight 1 or .3 per picture; family X itself is in neither. Control: real check characters with their measured 5 repeats, and light ordinary characters.
Near copies of a true picture (overlap of the ink above .85) are taken out of all sets. Drawing: shifts only, one start, few steps; official OCF. No test recording is read.
usage: broad.py mouse [each=22] [steps=80] [n=12] [seed=0] [wide=1]"""
import sys, time, zipfile
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
import ocfdiff
from ocfdiff import PAD, SH, fields, filt, unit
from dec import T, data
t0, m = time.time(), sys.argv[1]
arg = dict(each='22', steps='80', n='12', seed='0', lr='.4', fresh='20'); arg.update(q.split('=') for q in sys.argv[2:])
dev, each, steps, n, lr, temp = 'mps', int(arg['each']), int(arg['steps']), int(arg['n']), float(arg['lr']), 3.5
torch.manual_seed(int(arg['seed'])); rng = np.random.default_rng(int(arg['seed']))
D, N = Path('/tmp/siclink262'), 2748
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
lin = np.load(D / f'up_e/lin_{m}.npz')
rd = lambda t: (np.load(T / f'e_{m}_6_{t}.npz')['pred'].astype('f4') @ lin['lin'] + lin['off'])[N:]
z = np.load(T / 'pool.npz'); kind = z['kind']
fam, P, img, w = ['known', 'font', 'halves', 'strokes', 'rare'], [d['P'][:len(kind)]], [z['images'] >= 128], [np.array([1, 1, 1, .5])[kind]]
lab = [kind.astype(int)]
def add(name, p, x, f=None):
    f = np.ones(len(x), bool) if f is None else f
    fam.append(name) if name not in fam else None
    P.append(p[f].astype('f4')); img.append(x[f] >= 128); lab.append(np.full(f.sum(), fam.index(name))); w.append(np.ones(f.sum()))
add('rare', np.load(R / f'runs/exp262/cloud20/hvP_{m}_0.npy'), np.load(R / 'runs/exp262/cloud20/plango.npz')['images'])
g = np.load(D / 'gwn/gw_kept.npz'); gp = np.load(D / f'gwn/gwP_{m}.npy'); new = np.char.startswith(g['name'], 'new-'); gi = g['images']
add('new pairs', gp, gi, new)
g = np.load(D / 'so/gw_kept.npz'); s_ = np.char.startswith(g['name'], 'so'); gi = g['images']; gp = np.load(D / f'so/gwP_{m}.npy')
add('strokes out', gp, gi, s_)
zz = zipfile.ZipFile(D / 'gw/gw_kept.npz')                                          # 60,000 of the 209,733 glyphs of GlyphWiki, read in pieces
gp = np.load(D / f'gw/gwP_{m}.npy', mmap_mode='r'); f = np.zeros(len(gp), bool); f[np.random.default_rng(5).choice(len(gp), 60000, replace=False)] = True
with zz.open('images.npy') as fh:
    v = np.lib.format.read_magic(fh); shape = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(fh)[0]
    assert shape[0] == len(gp)
    gi = np.concatenate([np.frombuffer(fh.read(min(8192, shape[0] - a) * 4096), 'u1').reshape(-1, 64, 64)[f[a:a + 8192]] for a in range(0, shape[0], 8192)])
add('GlyphWiki', np.asarray(gp[f]), gi)
g = np.load(T / 'poolpx.npz'); c = g['code'][N:]; gi = g['images'][N:]; gp = rd('px')
add('first strokes', gp, gi, (c >= 200) & (c < 300)); add('last strokes', gp, gi, c >= 300)
if int(arg.get('wide', 0)):                                                       # the 24 small families of the set in use (Korean, kana, radicals, composed signs ...), with the weights in use (w_n.txt)
    g = np.load(T / 'poolw24.npz'); gi = g['images'][N:]; kw = np.array([float(x) for x in open(D / 'w_n.txt').read().split(',')])[g['code'][N:]]
    add('24 families', rd('w24'), gi); w[-1] = kw
add('framed', rd('st'), np.load(T / 'poolst.npz')['images'][N:])
del g, gi, gp, z
P, img, lab, w = np.concatenate(P), np.concatenate(img), np.concatenate(lab), np.concatenate(w)
print(m, f'{len(P)} pictures:', {f: int((lab == i).sum()) for i, f in enumerate(fam)}, f'{time.time() - t0:.0f}s', flush=True)
ink = img.reshape(len(img), -1).mean(1)
M, H, noise = P.shape[1], d['H'], d['noise']
def white(rep): return np.linalg.cholesky(np.linalg.inv((H @ H.T + np.diag(noise**2 / rep)).astype('f8'))).astype('f4')
L20, L5 = white(20), white(5)
WP = {20: P @ L20, 5: P @ L5}
INV = [f for f in fam if f not in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam]
base = np.isin(lab, [fam.index(f) for f in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam])
ok = base.copy(); ok[d['held']] = False                                            # check characters are never candidates
B = img.reshape(len(img), -1); s1 = B.sum(1).astype('f4')
truth, LL, names = [], {a: [] for a in ('usual', 'broad 1', 'broad .3')}, []
def judge(name, ids, q, rep, out):
    L = L20 if rep == 20 else L5
    W = WP[rep]; e = ((q @ L) @ W.T - .5 * (W**2).sum(1)) / temp
    x = np.concatenate([B[ids].astype('f4') @ B[a:a + 16384].astype('f4').T for a in range(0, len(B), 16384)], 1); iou = x / (s1[ids][:, None] + s1 - x)
    e[iou > .85] = -1e9
    o = lab == fam.index(out) if out else np.zeros(len(lab), bool)
    for a, v in (('usual', 0), ('broad 1', 1.), ('broad .3', .3)):
        k = np.where(ok & ~o, np.log(w), -1e9) if not v else np.where(ok & ~o, np.log(w), np.where(~base & ~o, np.log(v), -1e9))
        LL[a].append((e + k).astype('f4'))
    truth.append(ids); names.extend([name] * len(ids))
sim = lambda i: P[i] + rng.normal(size=(len(i), M)).astype('f4') @ H.T + rng.normal(size=(len(i), M)).astype('f4') * noise / 20**.5
h = d['held'][rng.permutation(len(d['held']))[:2 * each]]
judge('check characters, measured', h, d['one'][h][:, :5].mean(1), 5, None)
li = (ink > .12) & (ink < .20)
i = rng.choice(np.flatnonzero((lab == 1) & li), each, replace=False); judge('light font characters', i, sim(i), 20, None)
i = rng.choice(np.flatnonzero((lab == 4) & li), each, replace=False); judge('rare Unicode', i, sim(i), 20, 'rare')
if '24 families' in fam:
    i = rng.choice(np.flatnonzero((lab == fam.index('24 families')) & li), each, replace=False); judge('24 families (in the usual set)', i, sim(i), 20, None)
for f in INV:
    i = rng.choice(np.flatnonzero((lab == fam.index(f)) & li), each, replace=False); judge(f, i, sim(i), 20, f)
truth = np.concatenate(truth); names = np.array(names)
del B
src = (R / 'scripts/exp260_task4/mbr.py').read_text()                              # the drawing step itself, unchanged
FULL = 0; FRESH = int(arg['fresh'])
a_ = src.index('L_ = 64 + 2 * PAD'); b_ = src.index('shifted = targets'); c_ = src.index('def score(q, tg'); e_ = src.index('def several(')
exec(src[a_:b_] + src[c_:e_])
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
    res[a] = np.asarray(ocfdiff.official((x.astype('f4') / 255, img[truth].astype('u1'))))
    pf = {f: float(pr[:, torch.as_tensor(lab == i)].sum(1).mean()) for i, f in enumerate(fam)}
    print(f'{a}: expected {e1:.1f}, official {res[a].mean():.2f} | belief by family ' + ' '.join(f'{f} {v:.2f}' for f, v in pf.items() if v > .005) + f' | {time.time() - t0:.0f}s', flush=True)
np.savez(D / f'broad{"w" if int(arg.get("wide", 0)) else ""}_{m}_{arg["seed"]}.npz', names=names, truth=truth, **{k.replace(' ', '_'): v for k, v in res.items()})
u = res['usual']
for f in dict.fromkeys(names):
    k = names == f
    print(f'   {f:28s} {k.sum():3d} usual {u[k].mean():5.2f} | ' + ' | '.join(f'{a} {(res[a] - u)[k].mean():+5.2f} +- {(res[a] - u)[k].std() / k.sum()**.5:.2f}' for a in ('broad 1', 'broad .3')))
k = ~np.isin(names, ('check characters, measured', 'light font characters', '24 families (in the usual set)'))
print('   all held-out families        ' + ' | '.join(f'{a} {(res[a] - u)[k].mean():+5.2f} +- {(res[a] - u)[k].std() / k.sum()**.5:.2f}' for a in ('broad 1', 'broad .3')) + f' | {time.time() - t0:.0f}s')
