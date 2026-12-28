"""EXP262: real characters (hosts' font 29,628, rare 72,574) by whether their two parts are whole simple characters: the hosts' own rule for 40 characters of Task 1 (two of 22 simple characters), made wider. Writes groups of predictions for mixdiag.py wholereal.
A = both parts among the 200 simplest of the table, B = both parts are Kangxi radicals in their full form or among the 400 simplest, C = one part whole, the other a position form or not simple.      DIAGNOSIS only, nothing is fed back.      usage: wholereal.py mouse"""
import sys, pickle
import numpy as np
from diag import load, D
import programs2 as p2
from pathlib import Path
m = sys.argv[1]; OPS = '⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻'; ids = {}
for l in open(D / 'dl_ids/ids.txt', encoding='utf8'):
    p = l.rstrip('\n').split('\t')
    if len(p) >= 3 and p[0].startswith('U+'): ids[int(p[0][2:], 16)] = p[2]
rare = np.load(Path(__file__).resolve().parents[2] / 'runs/exp262/cloud20/plango.npz')['code'].astype(int); allc = np.r_[[ord(c) for c in np.load(D / 'names.npz')['names']], rare]
def split(s):
    def one(i):
        n = (3 if s[i] in '⿲⿳' else 2) if s[i] in OPS else 0; i += 1
        for _ in range(n): i = one(i)
        return i
    j = one(1); return s[1:j], s[j:one(j)]
d = load(m); rw = np.r_[np.flatnonzero(d['lab'] <= 1), np.flatnonzero(d['lab'] == d['fam'].index('rare'))]; assert len(rw) == len(allc), (len(rw), len(allc))
zz = np.load(D / f'strokes_{m}.npz'); s_ = zz['s']; cs = open(p2.U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()
A = set(cs[:200]); B = set(cs[:400]) | set(''.join(p2.KX.values())) | set('門車貝見馬魚鳥長風頁黑麥'); pos = set('氵亻扌忄衤灬宀⺮艹冫犭纟糹钅釒饣飠礻⺼阝刂攵罒𧾷訁讠冖疒辶廴'); out = {}
for c, i in zip(allc, rw):
    x = ids.get(int(c))
    if not x or x[0] not in OPS or x[0] in '⿲⿳⿻': continue
    try: a, b = split(x.split('[')[0])
    except Exception: continue
    lay = 'lr' if x[0] == '⿰' else 'tb' if x[0] == '⿱' else 'fr'; k = None
    if a in A and b in A: k = 'A'
    elif a in B - pos and b in B - pos: k = 'B'
    elif (a in B - pos) != (b in B - pos): k = 'C'
    elif len(a) == 1 and len(b) == 1: k = 'D'
    if k: out.setdefault(f'real {k} {lay}' + (' rare' if d['lab'][i] > 1 else ' font'), []).append(i)
print(m, {k: len(v) for k, v in out.items()}); rng = np.random.default_rng(0)
res = {}
for k, v in out.items():
    v = np.array(v); st = s_[np.searchsorted(rw, v)] if (np.diff(rw) > 0).all() else None
    for lo, hi in ((2, 7), (8, 10), (11, 14)):
        j = v if st is None else v[(st >= lo) & (st <= hi)]
        if len(j) >= 40: res[f'{k} {lo}-{hi}'] = np.asarray(d['P'][np.sort(rng.choice(j, min(len(j), 600), replace=False))])
print({k: len(v) for k, v in res.items()}); pickle.dump(res, open(D / f'wholereal_{m}.pkl', 'wb'))
