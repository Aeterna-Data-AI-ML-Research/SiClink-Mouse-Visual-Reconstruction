"""EXP262: the choice of the final practice set by the rule written down before (report, December 26, 11:36).      usage: choose.py [share=.15]"""
import glob
import sys
import numpy as np
R, share = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/', float(dict(a.split('=') for a in sys.argv[1:]).get('share', .15))
CAND = {'old': (('old20',), ('cold', 'old5')), 'all24': (('all20',), ('call', 'all5')), 'big': (('big20',), ('big5',)), 'all24 corrected': (('pall20',), ('pall5',)), 'big corrected': (('pbig20',), ('pbig5',))}
CHAR, NEW = ('font', 'recombined'), ('strokes', 'Japanese kana', 'radicals and single strokes', 'beside each other', 'above each other', 'three parts')


def load(names, m):
    for n in names:
        f = sorted(glob.glob(R + f'cloud?/v_{n}_{m}.npz'))
        if f:
            return np.load(f[-1])


real5 = {('old', 'mice1'): 36.77, ('all24', 'mice1'): 36.17}                          # job57, stopped after its check characters
print('set'.ljust(18) + ''.join(x.rjust(9) for x in ('mouse', 'real 5', *[k[:8] for k in CHAR + NEW], 'inside', 'value')))
val = {}
for c, (a, b) in CAND.items():
    for m in ('mice1', 'mice2'):
        x, y = load(a, m), load(b, m)
        g = lambda k: x[f'simulated {k}'][1].mean() if x is not None and f'simulated {k}' in x.files else np.nan
        r = y['scores'][1].mean() if y is not None else real5.get((c, m), np.nan)
        u, v = [r] + [g(k) for k in CHAR], [g(k) for k in NEW]
        t = (1 - share) * np.mean(u) + share * np.mean(v)
        val.setdefault(c, []).append(t)
        print(c.ljust(18) + m[-1].rjust(9) + ''.join(f'{q:9.2f}' for q in u + v + [g('one inside the other'), t]))
for c, v in val.items():
    print(f'{c:18s} mean value {np.mean(v):.2f}')
