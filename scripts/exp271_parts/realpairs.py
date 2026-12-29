"""EXP271, Dec 29: are the pairs of font-cut halves that FIT the real Task 4 shapes real (rare) characters?
Every half is named by the part it is in its source character (public CJKVI structure table: left part of a beside-character, upper part of an above-character, ...). A pair is "a real character" if the table
holds a character with exactly that structure (layout + first part + second part); "in the hosts' font" if that character is one of the 29,628 font pictures.
Compared: the best pair picture of every real shape (networks' plain fit, pairstates_u_<mouse>.npz), by gate class; against pairs drawn from the learned shares alone (what the stock gives by chance)
and against the pair lists of the shapes (sum rule). Public table and font only, plus the pair numbers already computed.      usage: realpairs.py"""
import re
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
IDC2, IDC3 = '⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻', '⿲⿳'; tok = re.compile(r'&[^;]+;|.', re.S)
ids, real = {}, {}
for line in open('/tmp/siclink262/dl_ids/ids.txt', encoding='utf-8'):
    if line.startswith('U+'):
        f = line.rstrip('\n').split('\t'); c = int(f[0][2:], 16); alt = [a.split('[')[0] for a in f[2:]]
        g = [a.split('[')[0] for a in f[2:] if '[' in a and 'G' in a.split('[')[1]] or alt
        ids[c] = g[0]
        for a in alt: real.setdefault(a, c)


def end(t, i):
    if i >= len(t): return i
    if t[i] in IDC2: return end(t, end(t, i + 1))
    if t[i] in IDC3: return end(t, end(t, end(t, i + 1)))
    return i + 1


def split(s):
    t = tok.findall(s)
    if not t or t[0] not in IDC2 + IDC3: return None
    out, i = [], 1
    for _ in range(3 if t[0] in IDC3 else 2):
        j = end(t, i); out.append(''.join(t[i:j])); i = j
    return t[0], out


code = np.load('/tmp/siclink262/base_codes.npz')['code']; infont = set(int(c) for c in code if c > 0)
z = np.load(R / 'runs/exp262/cloud17/hv_index.npz'); side, src = z['side'], z['src']
part = []
for s_, i in zip(side, src):                                           # the part a half is, by the structure of its source character; '' if the structure does not say
    sp = split(ids.get(int(code[i]), '')); op = '⿰' if s_ < 2 else '⿱'
    part.append(sp[1][s_ % 2] if sp and sp[0] == op and all(sp[1]) else '')
part = np.array(part, dtype=object); print(f'halves named by the structure table: {np.mean(part != ""):.0%} of {len(part)} (left {np.mean(part[side == 0] != ""):.0%}, right {np.mean(part[side == 1] != ""):.0%}, upper {np.mean(part[side == 2] != ""):.0%}, lower {np.mean(part[side == 3] != ""):.0%})')


def kind(a, b):
    """0 a part has no name, 1 no such character, 2 a real character outside the hosts' font, 3 a character of the hosts' font"""
    out = np.zeros(len(a), int)
    for j, (x, y) in enumerate(zip(a, b)):
        if part[x] == '' or part[y] == '': continue
        c = real.get(('⿰' if side[x] < 2 else '⿱') + part[x] + part[y]); out[j] = 1 if c is None else 3 if c in infont else 2
    return out


def line(k):
    n = (k > 0).sum(); return f'named {n:6d}: real character {np.mean(k[k > 0] >= 2):5.1%} (outside the font {np.mean(k[k > 0] == 2):5.1%}, in the font {np.mean(k[k > 0] == 3):5.1%})' if n else 'none named'


rng = np.random.default_rng(0)
NC = [(np.flatnonzero(side == 2 * q), np.flatnonzero(side == 2 * q + 1)) for q in (0, 1)]
for m in ('mice1', 'mice2'):
    o = 'mice2' if m == 'mice1' else 'mice1'; zp = np.load(f'/tmp/siclink262/partem_real_{o}.npz'); p = np.load(f'/tmp/siclink262/pairstates_u_{m}.npz'); zq = np.load('/tmp/siclink260/poolpp.npz'); tp = np.load(f'/tmp/siclink262/partem_top_{m}_x.npz')
    q = rng.choice(2, 200000, p=np.exp(zp['rho']) / np.exp(zp['rho']).sum()); a, b = np.zeros(len(q), int), np.zeros(len(q), int)
    for k_ in (0, 1):
        n = (q == k_).sum(); a[q == k_] = NC[k_][0][rng.choice(len(NC[k_][0]), n, p=np.exp(zp[f'a{k_}']) / np.exp(zp[f'a{k_}']).sum())]; b[q == k_] = NC[k_][1][rng.choice(len(NC[k_][1]), n, p=np.exp(zp[f'b{k_}']) / np.exp(zp[f'b{k_}']).sum())]
    print(f'{m}\n   pairs drawn from the learned shares alone (chance):      {line(kind(a, b))}')
    print(f'   the 200 best pairs of every shape (sum rule):            {line(kind(tp["a"][:, :200].ravel(), tp["b"][:, :200].ravel()))}')
    print(f'   the best pair of every shape by the sum rule:            {line(kind(tp["a"][:, 0], tp["b"][:, 0]))}')
    ta, tb, lead = zq['a'][p['top_a']] if p['top_a'].max() < len(zq['a']) and p['top_a'].max() > 9511 else p['top_a'], None, p['lead']
    ta, tb = p['top_a'], p['top_b']
    kk = kind(ta, tb)
    for name, sel in (('all 300 shapes', lead > -99), ('gate shut (lead <= 0)', lead <= 0), ('lead 0 to 2', (lead > 0) & (lead <= 2)), ('lead 2 to 5', (lead > 2) & (lead <= 5)), ('lead above 5', lead > 5)):
        print(f'   best pair picture by the networks, {name:22s} ({int(sel.sum()):3d} shapes): {line(kk[sel])}')
    np.savez(f'/tmp/siclink262/realpairs_{m}.npz', kind=kk, lead=lead)
