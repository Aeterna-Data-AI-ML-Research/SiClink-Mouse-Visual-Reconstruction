"""EXP262: are the new Task 4 shapes rare characters built from two SIMPLE parts, like the 40 rare characters at the end of the hosts' Task 1 list (two simple characters beside or above each other)?
Parts of every character from the public table cjkvi-ids (ids.txt, github.com/cjkvi/cjkvi-ids, based on the CHISE IDS database, GPL v2), read as data. A part counts as simple if its own picture has little ink
(limit: the heaviest part used in the 40 rare Task 1 characters) or if it has no picture and is not composed further.
Measured: share of the belief (temperature 1) that falls on such characters among all font characters of the practice set, against their share of the set, for check characters and real shapes.
A DIAGNOSIS on this computer, nothing is fed back.      usage: compound.py mouse"""
import sys
import re
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]
OPS = set('⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻')
ids = {}
for line in open(R / 'runs/exp262/ids_download/ids.txt', encoding='utf-8'):
    if line.startswith('#'):
        continue
    p = line.rstrip('\n').split('\t')
    if len(p) >= 3:
        ids[p[1]] = re.sub(r'\[[^\]]*\]', '', p[2])
U = Path('/Volumes/pics/kaggle/SiClink/Untitled/runs/exp227_cleanroom_t1')
code, ink = {}, {}
for f in sorted(U.glob('rest*.npz')):
    z = np.load(f)
    for c, im in zip(z['chars'], z['images']):
        code[im.tobytes()] = str(c)
        ink[str(c)] = float((im >= 128).mean())
pool = np.load(T / 'pool.npz')
kind, I = pool['kind'], pool['images']
ch = np.array([code.get(I[i].tobytes(), '') if kind[i] <= 1 else '' for i in range(len(I))])
print(f'{m}: characters with a name: known {np.sum((kind == 0) & (ch != ""))} of {np.sum(kind == 0)}, font {np.sum((kind == 1) & (ch != ""))} of {np.sum(kind == 1)}; table of parts: {len(ids)} characters', flush=True)
t1 = np.load(R / 'runs/exp257_t1_clean/t1_order.npz')
tc, ti = [str(c) for c in t1['chars']], (t1['images'] >= 128).mean((1, 2))
for c, v in zip(tc, ti):
    ink.setdefault(c, float(v))
for i in np.flatnonzero(kind == 0):
    if ch[i]:
        ink.setdefault(ch[i], float((I[i] >= 128).mean()))
rare = tc[-40:]
parts = [x for c in rare for x in ids.get(c, c) if x not in OPS]
pink = np.array([ink[x] for x in parts if x in ink])
lim = float(np.max(pink))
print(f'   the 40 rare Task 1 characters: {"".join(rare)} | their parts: {"".join(sorted(set(parts)))} | ink of the parts {pink.mean():.3f} (largest {lim:.3f}); ink of the 40 themselves {ti[-40:].mean():.3f}, of the first 150 of Task 1 {ti[:150].mean():.3f}, of all 340 {ti.mean():.3f}', flush=True)


def simple(x, lim):
    return ink[x] <= lim if x in ink else ids.get(x, x) == x


def kind_of(c, lim):
    s = ids.get(c)
    if s is None or s == c:
        return 'whole'
    if len(s) == 3 and s[0] in OPS:
        return 'two simple parts' if simple(s[1], lim) and simple(s[2], lim) else 'two parts, not both simple'
    return 'more parts'


d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], d['held'], d['Q']
font = np.flatnonzero((kind == 1) & (ch != ''))
for lim_, tag in ((lim, 'limit from Task 1'), (lim * .85, 'stricter'), (9., 'any two parts')):
    lab = np.array([kind_of(c, lim_) for c in ch[font]])
    C = lab == 'two simple parts'
    print(f'   {tag}: of {len(font)} font characters {C.sum()} have two simple parts ({C.mean():.1%}), two parts not both simple {np.mean(lab == "two parts, not both simple"):.1%}, more parts {np.mean(lab == "more parts"):.1%}, whole {np.mean(lab == "whole"):.1%}; '
          f'ink of the two-simple-part characters {np.mean([ink[c] for c in ch[font][C]]):.3f}, of the others {np.mean([ink[c] for c in ch[font][~C]]):.3f}; examples {"".join(ch[font][C][::max(1, C.sum() // 40)][:40])}', flush=True)
    Pf = P[font]
    for name, q, K, drop in (('check characters, 5 repeats', Y[held], 5, None), ('real shapes, 20 repeats', Q, 20, None)):
        A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K))
        PA = Pf @ A
        e = q @ PA.T - .5 * (PA * Pf).sum(1)
        w = np.exp(e - e.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        mass = w[:, C].sum(1)
        best = C[e.argmax(1)]
        # the same after the ink is matched: weight every font character so that both groups have the same ink distribution is not possible here; instead report the mass among characters of similar ink
        ik = np.array([ink[c] for c in ch[font]])
        lo = ik <= np.quantile(ik[C], .9)
        mass_lo = (w[:, C & lo].sum(1) / w[:, lo].sum(1).clip(1e-9))
        print(f'      {name:28s}: belief on two-simple-part characters {mass.mean():.3f} (their share of the font characters {C.mean():.3f}, so {mass.mean() / C.mean():.1f} times), best font character is one of them for {best.mean():.1%}; '
              f'among font characters of similar ink only: {mass_lo.mean():.3f} against a share of {C[lo].mean():.3f} ({mass_lo.mean() / C[lo].mean():.2f} times)', flush=True)
