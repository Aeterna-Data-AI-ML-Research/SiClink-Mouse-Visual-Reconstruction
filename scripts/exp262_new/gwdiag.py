"""EXP262: ninth guess about the new Task 4 shapes: real glyphs WITHOUT a character code (GlyphWiki, gwiki.py). Practice images + rare Unicode characters (plango.py) + GlyphWiki pictures (gwdedupe.py), no weights.
1. share of the shapes whose best image of all lies in each set, lead of GlyphWiki over the rest; yardsticks simulated from GlyphWiki, light ones, and check characters. 2. distance of the 300 responses as a whole set (as moments.py) by family of glyph name.
A DIAGNOSIS on this computer; nothing is fitted to the test recordings.      usage: gwdiag.py mouse rare_dir gw_dir"""
import re
import sys
import time
import numpy as np
from pathlib import Path
from scipy.linalg import sqrtm
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m, RA, GW = time.time(), sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
rng = np.random.default_rng(4)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], d['held'], d['Q']
code = np.load(RA / 'plango.npz')['code']
CR = np.load(RA / f'hvP_{m}_0.npy').astype('f4')
z = np.load(GW / 'gw_kept.npz')
name, IG = z['name'], z['images']
CG = np.load(GW / f'gwP_{m}.npy').astype('f4')
assert len(CG) == len(name) and len(CR) == len(code), (len(CG), len(name))
kind, Ip, Ir = np.load(T / 'pool.npz')['kind'], np.load(T / 'pool.npz')['images'], np.load(RA / 'plango.npz')['images']
ALL = np.concatenate([P, CR, CG]).astype('f4')
ink = np.concatenate([(x >= 128).mean((1, 2)) for x in (Ip, Ir, IG)])
a0, a1, M = len(P), len(P) + len(CR), P.shape[1]
def famof(n):
    for k, p in (('1 stroke out', 'so1-'), ('2 strokes out', 'so2-'), ('3 strokes out', 'so3-'), ('4 strokes out', 'so4-'), ('1 exchanged', 'so101-'), ('new left+right', 'new-lr'), ('new top+bottom', 'new-tb'), ('new frame+inside', 'new-in'), ('built (u2ff..)', r'u2ff'), ('Unicode, other form', r'u[0-9a-f]{4,5}($|-)'), ('koseki', 'koseki'), ('zihai', 'zihai'), ('dkw', 'dkw'), ('cdp parts', 'cdp'), ('cbeta', 'cbeta'), ('gt', 'gt'), ('toki', 'toki'), ('sawndip', 'sawn'), ('jgj', 'jgj'), ('twedu', 'twedu')):
        if re.match(p, n):
            return k
    return 'others'
fam = np.array([famof(n) for n in name])
fs = [f for f in np.unique(fam) if (fam == f).sum() >= 300]
grp = np.r_[np.where(kind == 0, 0, np.where(kind == 1, 1, 2)), np.full(len(CR), 3), np.full(len(CG), 4)]
gn = ['training', 'font', 'made-up', 'rare Unicode', 'GlyphWiki']
print(f'{m}: share of the pictures: ' + ', '.join(f'{gn[i]} {np.mean(grp == i):.0%}' for i in range(5)) + f' | GlyphWiki ink {ink[a1:].mean():.3f}, light (< .18) {np.mean(ink[a1:] < .18):.0%} | ' + ', '.join(f'{f} {np.sum(fam == f)}' for f in fs) + f' | {time.time() - t0:.0f}s', flush=True)


def run(nm, q, K, truth=None):
    A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K)).astype('f4')
    XA = ALL @ A
    h = .5 * (XA * ALL).sum(1)
    e = [q[i:i + 50].astype('f4') @ XA.T - h for i in range(0, len(q), 50)]
    best = np.concatenate([x.argmax(1) for x in e])
    lead = np.concatenate([x[:, a1:].max(1) - x[:, :a1].max(1) for x in e])
    bg = np.concatenate([x[:, a1:].argmax(1) for x in e])
    s = f'   {nm:42s} best of all: ' + ' '.join(f'{gn[i]} {np.mean(grp[best] == i):4.0%}' for i in range(5)) + f' | lead of GlyphWiki {lead.mean():+6.2f}, above 0 / 3 / 8: {np.mean(lead > 0):.0%} / {np.mean(lead > 3):.0%} / {np.mean(lead > 8):.0%}'
    if truth is not None:
        s += f' | TRUE one first {np.mean(best == truth):.0%}'
    print(s, flush=True)
    return lead, bg


sim = lambda idx, K: ALL[idx] + rng.normal(size=(len(idx), M)).astype('f4') @ H.T + rng.normal(size=(len(idx), M)).astype('f4') * noise / K**.5
run('check characters, 5 repeats', Y[held], 5)
lead, bg = run('REAL SHAPES, 20 repeats', Q, 20)
i1 = a1 + rng.choice(len(CG), 300, replace=False)
i2 = a1 + rng.choice(np.flatnonzero(ink[a1:] < .18), 300, replace=False)
run('simulated from GlyphWiki, 20', sim(i1, 20), 20, i1)
run('simulated from light GlyphWiki, 20', sim(i2, 20), 20, i2)
print('   family of the best GlyphWiki picture of the real shapes (share among the pictures): ' + ', '.join(f'{f} {np.mean(fam[bg] == f):.0%} ({np.mean(fam == f):.0%})' for f in fs))
print('   largest leads of real shapes: ' + ' '.join(f'{name[bg[i]]}{lead[i]:+.0f}' for i in np.argsort(-lead)[:16]), flush=True)
K = 25
Sg = H @ H.T + np.diag(noise**2 / 20)
Wh = np.linalg.inv(np.linalg.cholesky(Sg)).T
U = np.linalg.eigh(np.cov((P[::3] @ Wh).T))[1][:, ::-1][:, :K]
B = Wh @ U
def fre(a, b):
    ca, cb = np.cov(a.T), np.cov(b.T)
    return float(((a.mean(0) - b.mean(0))**2).sum() + np.trace(ca + cb - 2 * np.real(sqrtm(ca @ cb))))
sorts = {'font, light': np.flatnonzero((grp == 1) & (ink < .18)), 'rare Unicode, light': np.flatnonzero((grp == 3) & (ink < .18)), 'GlyphWiki, all': np.flatnonzero(grp == 4), 'GlyphWiki, light': np.flatnonzero((grp == 4) & (ink < .18))}
for f in fs:
    i = a1 + np.flatnonzero(fam == f)
    sorts[f] = i
    if (ink[i] < .18).sum() >= 300:
        sorts[f + ', light'] = i[ink[i] < .18]
q = Q @ B
for n, i in sorts.items():
    S_ = [sim(rng.choice(i, 300, replace=len(i) < 300), 20) @ B for _ in range(8)]
    print(f'   whole set, distance of the real shapes to {n:32s} {np.mean([fre(q, s) for s in S_]) - np.mean([fre(S_[k], S_[k + 4]) for k in range(4)]):+.1f}   (ink {ink[i].mean():.3f}, {len(i)})', flush=True)
print(f'   {time.time() - t0:.0f}s')
