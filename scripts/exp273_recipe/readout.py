"""EXP273: what do ALL shapes of a mouse together say about the recipe? Input: the plain fit of every recipe picture to every shape and the summed evidence of the old candidate sets
(exp271_parts/pairstates.py ... prior=flat dry=1 save=1 -> /tmp/siclink262/rawp_<tag>_<mouse>.npz), and the parameters of the pictures (recipe.py make -> pool<name>.npz 'par').
Model per shape: with share lam it is a recipe picture (family f with share pi_f, alike inside a family), else one of the old candidates with their weights; temperature of the drawing step (3.5).
1. lam and pi_f by EM per mouse; judged OUT OF SAMPLE: shares learned on one mouse, evidence gained per shape on the other (nats at this temperature).
2. per parameter (size of the inside, proportions kept, font weight, source of the frame): share of the belief against share of the pictures, with the shares of the other mouse as prior;
   standard error from resampling the shapes. 1 = the recordings do not care.
3. the inner characters: how concentrated, do the two mice agree, are the hosts' 22 simple characters of Task 1 favoured, and by stroke count.
Uses the unlabelled Task 4 test recordings (hosts' FAQ of Dec 28, answer 2), or simulated shapes (tag of a sim run). This computer only.
usage: readout.py pool tag [temp=3.5] [out=]      tag = the out name given to pairstates.py (rawp_<tag>_<mouse>.npz)"""
import sys
import numpy as np
from scipy.special import logsumexp
name, tag = sys.argv[1], sys.argv[2]; arg = dict(temp='3.5', out=''); arg.update(q.split('=') for q in sys.argv[3:]); T = float(arg['temp'])
z = np.load(f'/tmp/siclink260/pool{name}.npz'); P, fam, kind = z['par'], [str(x) for x in z['fam']], z['code'][2748:]; n = len(P); F = P[:, 0].astype(int); nf = len(fam)
H22 = '不井千口土大女子山川工弓心斤日月木水火牛王石'; inner = [str(x) for x in z['inner']]; ic = np.array([inner.index(chr(int(c))) for c in P[:, 2]])
M = {}
for m in ('mice1', 'mice2'):
    r = np.load(f'/tmp/siclink262/rawp_{tag}_{m}.npz'); M[m] = dict(e=r['rawp'].astype('f8') / T, zo=r['zo'] - float(r['lwold']))      # zo: log of the old sets' evidence per unit of prior
onehot = np.zeros((n, nf)); onehot[np.arange(n), F] = 1; cnt = onehot.sum(0)


def famev(d): return np.stack([logsumexp(d['e'][:, F == f], 1) - np.log(cnt[f]) for f in range(nf)], 1) - d['zo'][:, None]      # [shapes, families]: evidence of a family per unit of prior, relative to the old sets


def em(a, it=300, pull=.5):
    S, K = a.shape; lam, pi = .1, np.full(K, 1 / K); x = np.exp(a - a.max(1, keepdims=True)); off = np.exp(-a.max(1))
    for _ in range(it):
        num = lam * pi * x; den = num.sum(1) + (1 - lam) * off; r = num / den[:, None]; lam = (r.sum() + pull * .1) / (S + pull); pi = (r.sum(0) + pull / K) / (r.sum() + pull)
    return lam, pi


def gain(a, lam, pi): return np.log((1 - lam) + lam * (np.exp(a) * pi).sum(1))


A = {m: famev(M[m]) for m in M}; fit = {m: em(A[m]) for m in M}
print(f'pool{name} ({n} pictures, {nf} families), tag {tag}, temperature {T}')
for m, o in (('mice1', 'mice2'), ('mice2', 'mice1')):
    lam, pi = fit[m]; g_in, g_out, g_flat = gain(A[m], lam, pi), gain(A[m], *fit[o]), gain(A[m], .1, cnt / cnt.sum())
    print(f'{m}: share of the shapes that are recipe pictures (learned) {lam:.3f} | evidence per shape: own shares {g_in.mean():+.3f}, shares of the OTHER mouse {g_out.mean():+.3f} +- {g_out.std() / len(g_out)**.5:.3f}, '
          f'flat 10% {g_flat.mean():+.3f} | shapes with more than half of the belief on the recipe (other mouse\'s shares): {int((g_out > np.log(2 * (1 - fit[o][0]))).sum())}')
    print('   family shares: ' + ' '.join(f'{fam[f]} {pi[f]:.3f}' for f in np.argsort(-pi)))
print(f'   family shares of the two mice: correlation {np.corrcoef(fit["mice1"][1], fit["mice2"][1])[0, 1]:.2f}')
R = {}
for m, o in (('mice1', 'mice2'), ('mice2', 'mice1')):                    # belief of every shape on every picture, with the OTHER mouse's lam and family shares as prior
    lam, pi = fit[o]; lp = M[m]['e'] + np.log(lam * pi[F] / cnt[F]); lo = M[m]['zo'] + np.log(1 - lam); den = np.logaddexp(logsumexp(lp, 1), lo); R[m] = np.exp(lp - den[:, None])
rng = np.random.default_rng(0)


def enrich(col, bins, names, sel, label):
    """share of the belief / share of the pictures per bin, inside the pictures 'sel'"""
    b = np.digitize(col, bins) if bins is not None else col.astype(int); K = len(names); G = np.zeros((n, K)); G[np.arange(n), b] = 1; G *= sel[:, None]; pr = G.sum(0) / G.sum()
    txt = []
    for m in M:
        ms = R[m] @ G; tot = ms.sum(1); v = ms.sum(0) / tot.sum() / pr; bs = []
        for _ in range(200): j = rng.integers(0, 300, 300); bs.append(ms[j].sum(0) / tot[j].sum() / pr)
        txt.append(m + ': ' + '  '.join(f'{names[k]} {v[k]:.2f}+-{np.std(bs, 0)[k]:.2f}' for k in range(K)))
    print(f'   {label}: ' + ' | '.join(txt))


for kd, kn in ((0, 'FRAMES'), (1, 'LINES')):
    sel = kind == kd; print(f'{kn} ({int(sel.sum())} pictures): share of the belief / share of the pictures')
    enrich(P[:, 3], np.array([.7, .8, .9, 1.0, 1.08]), ['<.7', '.7-.8', '.8-.9', '.9-1', '1-1.08', '>1.08'], sel, 'size of the inside')
    enrich(P[:, 4], None, ['pulled to box', 'proportions kept'], sel, 'proportions')
    enrich(P[:, 5], None, ['light', 'regular', 'bold'], sel, 'font weight')
    enrich(P[:, 6], None, ['frame glyph', 'donor piece'], sel, 'frame / line from')
    w = (P[:, 10] - P[:, 8]) * np.where(P[:, 4] > 0, 1, 1); h = P[:, 11] - P[:, 9]
    enrich(w, np.quantile(w[sel], [.25, .5, .75]), ['narrow', 'mid-', 'mid+', 'wide'], sel, 'width of the inside box (quarters)')
    enrich(h, np.quantile(h[sel], [.25, .5, .75]), ['low', 'mid-', 'mid+', 'high'], sel, 'height of the inside box (quarters)')
ms = {m: (R[m].sum(0)[:, None] * np.eye(len(inner))[ic]).sum(0) for m in M}; pri = np.bincount(ic, minlength=len(inner)) / n; U = '/Volumes/pics/kaggle/SiClink/Untitled/'
cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines(); rank = np.array([cs.index(c) if c in cs else 9999 for c in inner])
print('INNER CHARACTERS (share of the belief / share of the pictures)')
for m in M:
    v = ms[m] / ms[m].sum(); en = v / pri; eff = 1 / (v**2).sum(); grp = lambda k: v[k].sum() / pri[k].sum(); h = np.array([c in H22 for c in inner])
    print(f'   {m}: effective number of inner characters {eff:.0f} of {len(inner)} | hosts\' 22 of Task 1: {grp(h):.2f} | 1-3 strokes {grp(rank < 69):.2f}, 4 strokes {grp((rank >= 69) & (rank < 200)):.2f}, 5-6 strokes {grp((rank >= 200) & (rank < 400)):.2f}, '
          f'radicals outside the table {grp(rank == 9999):.2f} | highest: ' + ' '.join(f'{inner[k]}{en[k]:.1f}' for k in np.argsort(-en)[:25]))
e1, e2 = (np.log((ms[m] / ms[m].sum() + 1e-4) / (pri + 1e-4)) for m in M); print(f'   the two mice on the inner characters: correlation of the log shares {np.corrcoef(e1, e2)[0, 1]:.2f}')
if arg['out']: np.savez(arg['out'], lam=[fit[m][0] for m in M], pi=np.stack([fit[m][1] for m in M]), inner1=ms['mice1'], inner2=ms['mice2'])
