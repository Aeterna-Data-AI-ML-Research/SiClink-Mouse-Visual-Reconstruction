"""EXP272: the learned stock of parts (partem.py shares over 9,511 font-cut halves) summed by the NAME of the part (public structure table), per mouse, layout and side.
How concentrated is it? Shares of halves without a name are listed as '?'.      usage: stock.py"""
import re, sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; tok = re.compile(r'&[^;]+;|.', re.S); IDC2, IDC3 = '⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻', '⿲⿳'
ids = {}
for line in open('/tmp/siclink262/dl_ids/ids.txt', encoding='utf-8'):
    if line.startswith('U+'):
        f = line.rstrip('\n').split('\t'); g = [a.split('[')[0] for a in f[2:] if '[' in a and 'G' in a.split('[')[1]] or [a.split('[')[0] for a in f[2:]]; ids[int(f[0][2:], 16)] = g[0]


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


code = np.load('/tmp/siclink262/base_codes.npz')['code']; z = np.load(R / 'runs/exp262/cloud17/hv_index.npz'); side, src = z['side'], z['src']
part = []
for s_, i in zip(side, src):
    sp = split(ids.get(int(code[i]), '')); op = '⿰' if s_ < 2 else '⿱'; part.append(sp[1][s_ % 2] if sp and sp[0] == op and all(sp[1]) else '?')
part = np.array(part, dtype=object)
for m in ('mice1', 'mice2'):
    zp = np.load(f'/tmp/siclink262/partem_real_{m}.npz'); rho = np.exp(zp['rho']); rho /= rho.sum(); print(f'{m}: layouts beside {rho[0]:.2f}, above {rho[1]:.2f}')
    for q, lay in ((0, 'beside'), (1, 'above')):
        for key, sd, nm in ((f'a{q}', 2 * q, 'first'), (f'b{q}', 2 * q + 1, 'second')):
            p = np.exp(zp[key]); p /= p.sum(); names = part[side == sd]; agg = {}
            for n_, v in zip(names, p): agg[n_] = agg.get(n_, 0) + v
            top = sorted(agg.items(), key=lambda t: -t[1]); cum = np.cumsum([v for _, v in top]); n50, n80 = int(np.searchsorted(cum, .5)) + 1, int(np.searchsorted(cum, .8)) + 1
            ent = float(np.exp(-sum(v * np.log(v) for _, v in top if v > 0)))
            print(f'   {lay:6s} {nm:6s}: {len(p)} halves, {len(agg)} names; half of the share in {n50} names, 80% in {n80}; effective number {ent:.0f} | ' + ' '.join(f'{n_}{v * 100:.0f}' for n_, v in top[:28]))
