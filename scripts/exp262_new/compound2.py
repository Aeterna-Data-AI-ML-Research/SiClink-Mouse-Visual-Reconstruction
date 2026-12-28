"""EXP262: how many characters of the whole Unicode table are built from two parts of the stock that the hosts used for the 40 rare characters of Task 1? Counts by block, to see whether a rule of the hosts gives about 600.
Reads the public parts table (cjkvi-ids) and our own lists of training and Task 1 characters. No recording is read.   usage: compound2.py"""
import re
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
OPS = set('⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻')
ids = {}
for line in open(R / 'runs/exp262/ids_download/ids.txt', encoding='utf-8'):
    if line.startswith('#'):
        continue
    p = line.rstrip('\n').split('\t')
    if len(p) >= 3:
        ids[p[1]] = [re.sub(r'\[[^\]]*\]', '', q) for q in p[2:]]
t1 = np.load(R / 'runs/exp257_t1_clean/t1_order.npz')
tc = [str(c) for c in t1['chars']]
U = Path('/Volumes/pics/kaggle/SiClink/Untitled/runs/exp227_cleanroom_t1')
import numpy as np
pool = np.load('/tmp/siclink260/pool.npz')
code = {}
for f in sorted(U.glob('rest*.npz')):
    z = np.load(f)
    for c, im in zip(z['chars'], z['images']):
        code[im.tobytes()] = str(c)
known = {code.get(x.tobytes(), '') for x in pool['images'][pool['kind'] == 0]}
fontset = {code.get(x.tobytes(), '') for x in pool['images'][pool['kind'] == 1]}
seen = known | set(tc)
print(f'training characters {len(known)}, Task 1 characters {len(tc)}, font characters of the practice set {len(fontset)}')
rare = tc[-40:]
stock22 = sorted({x for c in rare for x in ids[c][0] if x not in OPS})
print('stock of the 40 rare Task 1 characters:', ''.join(stock22), len(stock22))
print('how the 40 are built:', ' '.join(f'{c}={ids[c][0]}' for c in rare))
VAR = {'氵': '水', '忄': '心', '灬': '火', '牜': '牛', '⺩': '王', '𤣩': '王', '扌': '手', '亻': '人', '讠': '言', '訁': '言', '钅': '金', '釒': '金', '饣': '食', '飠': '食', '纟': '糸', '糹': '糸', '犭': '犬', '礻': '示', '衤': '衣', '⺼': '月', '艹': '艸', '⺮': '竹',
       '刂': '刀', '阝': '阜', '⻊': '足', '𧾷': '足', '罒': '网', '爫': '爪', '⺌': '小', '⺍': '小', '氺': '水', '巛': '川', '⺊': '卜', '𠂉': '人', '㔾': '卩', '⺈': '刀', '攵': '攴', '夂': '夂', '彳': '彳', '辶': '辵', '廴': '廴', '宀': '宀', '冖': '冖', '疒': '疒'}
norm = lambda x: VAR.get(x, x)


def block(c):
    o = ord(c)
    for a, b, n in ((0x4E00, 0x9FFF, 'main block'), (0x3400, 0x4DBF, 'Extension A'), (0x20000, 0x2A6DF, 'Extension B'), (0x2A700, 0x2EBEF, 'Extensions C to F'), (0x30000, 0x323AF, 'Extensions G, H')):
        if a <= o <= b:
            return n
    return 'other'


def count(name, stock, forms=('⿰', '⿱'), show=0):
    st = set(stock)
    out = {}
    for c, alts in ids.items():
        for s in alts[:1]:
            if len(s) == 3 and s[0] in forms and norm(s[1]) in st and norm(s[2]) in st:
                out[c] = s
    by = {}
    for c in out:
        by.setdefault(block(c), []).append(c)
    new = [c for c in out if c not in seen]
    infont = [c for c in new if c in fontset]
    print(f'{name} ({len(st)} parts, forms {"".join(forms)}): {len(out)} characters in all | ' + ', '.join(f'{k} {len(v)}' for k, v in sorted(by.items(), key=lambda t: -len(t[1]))) +
          f' | in training {sum(c in known for c in out)}, in Task 1 {sum(c in tc for c in out)} (of the 40 rare: {sum(c in rare for c in out)}), new {len(new)}, of these in our font set {len(infont)}')
    if show:
        print('   new ones in the font set:', ''.join(sorted(infont))[:show])
    return out


ALL = '⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻'
count('stock of the 40', stock22, show=400)
count('stock of the 40', stock22, ALL)
first = tc[:150]
count('first 150 of Task 1', first)
count('first 150 of Task 1', first, ALL)
whole = [c for c in tc if len(ids.get(c, [c])[0]) == 1]
print('Task 1 characters that are not composed:', len(whole), ''.join(whole))
count('Task 1 characters that are not composed', whole, show=300)
count('Task 1 characters that are not composed', whole, ALL)
kw = [c for c in known if c and len(ids.get(c, [c])[0]) == 1]
print('training characters that are not composed:', len(kw), ''.join(sorted(kw)))
count('all characters of the 3,088 that are not composed', whole + kw)
count('all characters of the 3,088 that are not composed', whole + kw, ALL)
