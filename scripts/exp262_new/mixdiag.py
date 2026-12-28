"""EXP262: which MIXTURE of sorts and programs has the same cloud of responses as the real shapes (kernel mean matching on the MMD of progdiag.py)? Weights >= 0, sum 1; error bars from halves of the real shapes.
Also the floor: responses measured for check characters (no network has seen them) against their own predictions + noise: how large is the distance when the pictures ARE right?
A DIAGNOSIS on this computer, nothing is fed back.      usage: mixdiag.py mouse pool:tag:module [pool:tag:module ...]"""
import sys, importlib
import numpy as np
from diag import load, D
from dec import data
T = '/tmp/siclink260/'; m = sys.argv[1]; d = load(m); P, lab, fam, ink, q, L = d['P'], d['lab'].copy(), d['fam'], d['ink'], d['q'], d['L']; rng = np.random.default_rng(0); N = 2748
no = lambda n: rng.normal(size=(n, 300)).astype('f4'); sq = lambda a, b: (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
s0 = np.median(sq(q, q)[np.triu_indices(300, 1)]); ker = lambda x, y: sum(np.exp(-sq(x, y) / (f * s0)) for f in (.25, .5, 1., 2.)) / 4
off = lambda k: (k.sum() - np.trace(k)) / len(k) / (len(k) - 1)
G, SRC = {}, {}
z = np.load(D / f"strokes_{m}.npz")["W"]; i0 = np.flatnonzero(d['lab'] <= 1); a = np.flatnonzero(z[:len(i0)] > 0); G['chars same strokes'] = np.asarray(P[np.sort(i0[rng.choice(a, 1500, p=z[a] / z[a].sum())])])
lab[lab == 0] = 1
for i, f in enumerate(fam):
    j = np.flatnonzero((lab == i) & (ink < .22))
    if i and len(j) > 300: G[f] = np.asarray(P[np.sort(rng.choice(j, 1500, replace=False))])
    if i and 'inkbins' in sys.argv:                                      # every sort in four ink classes: a fair chance for the sorts to match simple shapes
        for lo, hi in ((.0, .125), (.125, .15), (.15, .175), (.175, .2)):
            j = np.flatnonzero((lab == i) & (ink >= lo) & (ink < hi))
            if len(j) > 400: G[f'{f} {lo}'] = np.asarray(P[np.sort(rng.choice(j, 400, replace=False))])
if 'bylayout' in sys.argv:                                               # real characters (font and rare) by layout and number of strokes: chosen evenly over layouts?
    zz = np.load(D / f'strokes_{m}.npz'); rw = np.r_[i0, np.flatnonzero(d['lab'] == fam.index('rare'))]; s_, c_ = zz['s'], zz['cl']; isr = np.arange(len(rw)) >= len(i0)
    for nme, cc in (('lr', [0]), ('tb', [1]), ('box', [4]), ('open', [5, 6, 7]), ('corner', [8, 9]), ('wrap', [10]), ('one', [11, 12]), ('three', [2, 3])):
        for lo, hi in ((1, 5), (6, 7), (8, 9), (10, 12)):
            j = rw[np.flatnonzero(np.isin(c_, cc) & (s_ >= lo) & (s_ <= hi))]
            if len(j) >= 40: G[f'char {nme} {lo}-{hi}'] = np.asarray(P[np.sort(rng.choice(j, min(len(j), 600), replace=False))]); SRC[f'char {nme} {lo}-{hi}'] = 'chars'
if 'wholereal' in sys.argv:                                              # real characters (font and rare) whose two parts are both whole simple characters, by layout: the hosts' own rule for 40 characters of Task 1, wider
    import subprocess, pickle
    f_ = D / f'wholereal_{m}.pkl'
    if not f_.exists(): subprocess.run([sys.executable, '-B', 'wholereal.py', m], check=True)
    for k_, X_ in pickle.load(open(f_, 'rb')).items():
        if len(X_) >= 40: G[k_] = X_[rng.choice(len(X_), min(len(X_), 600), replace=False)]; SRC[k_] = 'wholereal'
if 'otherfonts' in sys.argv:                                             # ordinary characters in six other fonts, by strokes; glyphs of the hosts' font without a code
    import zipfile
    zf = np.load(D / 'fonts.npz'); cz = open('/Volumes/pics/kaggle/SiClink/Untitled/.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:3500]; RR = D.parent.parent / 'Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262'
    for c_ in (14, 15, 17):
        for k_ in (0, 1):
            f_ = RR / f'cloud{c_}/hvP_{m}_{k_}.npy'
            if f_.exists() and np.load(f_, mmap_mode='r').shape[0] == len(zf['font']): XF = np.load(f_).astype('f4') @ L
    for i_, n_ in enumerate(('serif', 'kai', 'light', 'bold', 'hira', 'heiti')):
        for lo, hi in ((0, 220), (220, 620), (620, 1500)): j = np.flatnonzero((zf['font'] == i_) & (zf['char'] >= lo) & (zf['char'] < hi)); G[f'{n_} {lo}'] = XF[rng.choice(j, min(len(j), 400), replace=False)]; SRC[f'{n_} {lo}'] = 'fonts'
u = np.load(D / f'up_e/lin_{m}.npz')
for arg_ in [x for x in sys.argv[2:] if ":" in x]:
    pool, tag, mod = arg_.split(':'); X = (np.load(T + f'e_{m}_6{tag}.npz')['pred'][N:].astype('f4') @ u['lin'] + u['off']) @ L; code = np.load(T + f'{pool}.npz')['code'][N:]
    for p, n in enumerate(importlib.import_module(mod).PROG):
        if (code == p).sum() < 100: continue
        G[mod[8:] + ' ' + ' '.join(map(str, n))] = X[code == p]; SRC[mod[8:] + ' ' + ' '.join(map(str, n))] = mod
K = list(G); S = [G[k] + no(len(G[k])) for k in K]; S2 = [G[k] + no(len(G[k])) for k in K]
A = np.array([[ker(S[i], S2[j]).mean() if i != j else off(ker(S[i], S[i])) for j in range(len(K))] for i in range(len(K))]); A = (A + A.T) / 2
def fit(q, idx=None):
    b = np.array([ker(s, q).mean() for s in S]); c = off(ker(q, q)); idx = np.arange(len(K)) if idx is None else np.array(idx); AA, bb = A[np.ix_(idx, idx)], b[idx]; w = np.full(len(idx), 1 / len(idx))
    for _ in range(6000): g = AA @ w - bb; w = w * np.exp(-8 * (g - g @ w)); w /= w.sum()
    o = np.zeros(len(K)); o[idx] = w; return o, 1e3 * (o @ A @ o - 2 * o @ b + c), 1e3 * (np.diag(A) - 2 * b + c)
w, v, one = fit(q); B = np.array([fit(q[rng.permutation(300)[:150]])[0] for _ in range(10)]).std(0)
print(f'{m}: best mixture, distance {v:.1f} (alone: ' + ', '.join(f'{K[i]} {one[i]:.1f}' for i in np.argsort(one)[:14]) + ')\n   weights: ' + ' | '.join(f'{K[i]} {100 * w[i]:.0f} +- {100 * B[i]:.0f}' for i in np.argsort(-w)[:16] if w[i] > .015))
if len(sys.argv) > 3 or 'all' in sys.argv: print('   every one alone: ' + ' | '.join(f'{K[i]} {one[i]:.1f}' for i in range(len(K))))
e = data(m, 6, '_famb', 300, .5, None, 'oofu'); y, ns = e['Y'][e['held']].astype('f4') @ L, e['noise']; pr = e['P'][e['held']].astype('f4') @ L
Ds = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = e['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(ns**2 / 5); l, U = np.linalg.eigh(C0); H = np.linalg.cholesky(L.T @ (Ds[:, None] * ((U * l.clip(1e-4)) @ U.T) * Ds + np.diag(ns**2 / 5)) @ L)
x = np.concatenate([pr + no(len(pr)) @ H.T.astype('f4') for _ in range(3)]); hv = [rng.permutation(len(y)) for _ in range(20)]; v0 = 1e3 * (off(ker(y, y)) + off(ker(x[:len(y)], x[:len(y)])) - 2 * ker(y, x).mean()); vh = [1e3 * (off(ker(y[i[:150]], y[i[:150]])) + off(ker(x[len(y):][i[150:]], x[len(y):][i[150:]])) - 2 * ker(y[i[:150]], x[len(y):][i[150:]]).mean()) for i in hv]
print(f'   floor: {len(y)} check characters, measured (5 trials) against their own predictions + noise: {v0:.1f}; disjoint halves {np.mean(vh):.1f} +- {np.std(vh):.1f}')
if 'control' in sys.argv:
    comp = [i for i, k in enumerate(K) if k not in ('chars same strokes', 'font', 'rare', 'GlyphWiki', 'halves', 'strokes out', 'new pairs', 'strokes', 'first strokes', 'last strokes', '24 families')]; nat = [i for i in range(len(K)) if i not in comp]
    is_nat = np.isin(np.arange(len(K)), nat)
    def line(n, q): a, va, _ = fit(q); _, vc, _ = fit(q, comp); _, vn, _ = fit(q, nat); print(f'   {n:44s} all groups {va:5.1f}, made of whole parts {100 * a[~is_nat].sum():3.0f}% | only whole-part programs {vc:5.1f} | only the other sorts {vn:5.1f}', flush=True)
    line('REAL', q); h = rng.permutation(300); line('REAL, half 1', q[h[:150]]); line('REAL, half 2', q[h[150:]])
    rest = np.setdiff1d(np.arange(len(P)), []); base = i0[rng.choice(a, 900, p=z[a] / z[a].sum())]
    for t in range(3): line(f'control: characters, same strokes ({t + 1})', np.asarray(P[np.sort(base[300 * t:300 * t + 300])]) + no(300))
    for f in ('strokes out', 'rare', 'GlyphWiki'): j = np.flatnonzero((lab == fam.index(f)) & (ink < .19)); line('control: light ' + f, np.asarray(P[np.sort(rng.choice(j, 300, replace=False))]) + no(300))
    kk = [i for i in comp if len(G[K[i]]) >= 250][:: max(1, len(comp) // 25)]; x = np.concatenate([G[K[i]][rng.choice(len(G[K[i]]), 300 // len(kk) + 1)] for i in kk])[:300]; line('control: whole-part programs, evenly', x + no(len(x)))

if 'pools' in sys.argv:                                                  # by pool: which set of programs explains the shapes best on its own, and in pairs
    src = np.array([SRC.get(k, 'sorts') for k in K]); U_ = list(dict.fromkeys(src)); h = [rng.permutation(300)[:150] for _ in range(6)]
    for n, x in (('REAL', q), ('control: characters, same strokes', np.asarray(P[np.sort(i0[rng.choice(a, 300, p=z[a] / z[a].sum())])]) + no(300))):
        print('  ', n); al = fit(x)[0]; print('      weights: ' + ' | '.join(f'{K[i]} {100 * al[i]:.0f}' for i in np.argsort(-al)[:14] if al[i] > .015)); print('      all together: ' + ', '.join(f'{u} {100 * al[src == u].sum():.0f}%' for u in U_), f'distance {fit(x)[1]:.1f}')
        for u in U_ + ['programs2+programs3', 'programs2+programs5', 'chars+programs5', 'programs2+programs3+programs4+programs5', 'chars+programs2', 'chars+programs2+programs3', 'chars+fonts', 'chars+programs2+programs3+fonts', 'chars+wholereal', 'wholereal+programs2']:
            if not set(u.split('+')) <= set(src): continue
            ix = np.flatnonzero(np.isin(src, u.split('+'))); v = fit(x, ix)[1]; e = np.std([fit(x[j], ix)[1] for j in h]) / 2**.5; print(f'      only {u:22s} ({len(ix):2d} groups) distance {v:.1f} +- {e:.1f}', flush=True)
