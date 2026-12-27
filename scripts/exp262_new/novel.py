"""EXP262: are the too frequent parts of the real shapes those whose combinations DO NOT EXIST as characters? For every left / top / frame part of partsof.py: share of the pairs (part x the 220 simplest second parts) that exist in the CJKVI table (89,000 characters),
against the excess of the part among the real shapes (both mice). A program that draws pairs and throws away the existing ones would give a negative relation.      A DIAGNOSIS on this computer, nothing is fed back.      usage: novel.py"""
import collections
import numpy as np
from pathlib import Path
D = Path('/tmp/siclink262'); OPS = '⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻'
def split(s):
    def one(i):
        if i >= len(s): return i
        n = (3 if s[i] in '⿲⿳' else 2) if s[i] in OPS else 0; i += 1
        for _ in range(n): i = one(i)
        return i
    o, i = [], 1
    for _ in range(3 if s[0] in '⿲⿳' else 2): j = one(i); o.append(s[i:j]); i = j
    return o
cs = open('/Volumes/pics/kaggle/SiClink/Untitled/.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines(); simple = set(cs[:220])
ex = collections.defaultdict(set); al = collections.Counter()
for l in open(D / 'dl_ids/ids.txt', encoding='utf8'):
    q = l.rstrip('\n').split('\t')
    if len(q) < 3 or not q[0].startswith('U+'): continue
    for s in q[2:]:
        s = s.split('[')[0]
        if s and s[0] in OPS and s[0] not in '⿲⿳':
            try: a, b = split(s)
            except ValueError: continue
            g = 'left' if s[0] == '⿰' else 'top' if s[0] == '⿱' else 'frame'
            if b in simple: ex[g, a].add(b)
            if a in simple: ex['bottom' if g == 'top' else 'right' if g == 'left' else '-', b].add(a)
r = lambda x, y: np.corrcoef(x, y)[0, 1]; rk = lambda x: np.argsort(np.argsort(x)).astype(float)
z = {m: np.load(D / f'partsof_{m}.npz') for m in ('mice1', 'mice2')}
for g in ('left', 'top', 'frame', 'right', 'bottom'):
    k = [str(x) for x in z['mice1'][f'{g}_0']]; w = z['mice1'][f'{g}_1'][:-1]; sh = np.array([len(ex[g, a]) / 220 for a in k]); ra = {m: z[m][f'{g}_2'][:-1] for m in z}; sim = {m: z[m][f'{g}_3'][:-1] for m in z}; big = w * 300 > .4
    lr = lambda p: np.log((p + 3e-4) / (w + 3e-4))
    print(f'{g:7s} {big.sum():3d} parts | share of its simple pairs that exist, against the log excess: ' + ', '.join(f'{m} {r(rk(sh[big]), rk(lr(ra[m])[big])):+.2f} (simulated characters {r(rk(sh[big]), rk(lr(sim[m])[big])):+.2f})' for m in z))
    o = np.argsort(-sh); e = 150 * (ra['mice1'] + ra['mice2']); print('        most existing: ' + ' '.join(f'{k[i]}{100 * sh[i]:.0f}%:{e[i]:.0f}({300 * w[i]:.0f})' for i in o[:22])); q = np.argsort(-(e - 300 * w))[:18]; print('        most in excess: ' + ' '.join(f'{k[i]}{100 * sh[i]:.0f}%:{e[i]:.0f}({300 * w[i]:.0f})' for i in q))
