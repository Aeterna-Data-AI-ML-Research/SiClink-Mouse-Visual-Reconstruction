"""EXP262: z1 against z3 (and z2) by the rule of 12:55, December 26: mean of (real characters, simulated font, two halves = mean of kinds 2 and 5, three parts).      usage: choose2.py"""
import glob
import numpy as np
f = lambda n, m: np.load(sorted(glob.glob(f'/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/cloud?/v_{n}_{m}.npz'))[-1])
S, D = {}, {}
for m in ('mice1', 'mice2'):
    for v in ('1', '2', '3', '4'):
        try:
            r, s = f('z' + v, m), f('s' + v, m)
        except IndexError:
            print(m, 'z' + v, 'missing')
            continue
        q = {k.replace('simulated ', ''): s[k][1] for k in s.files if k.startswith('simulated')}
        q['real'] = r['scores'][1]
        S[v, m] = q
        val = np.mean([q['real'].mean(), q['font'].mean(), (q['recombined'].mean() + q['halves'].mean()) / 2, q['thirds'].mean()])
        D.setdefault(v, []).append(val)
        print(m, 'z' + v, ' '.join(f'{k} {x.mean():.2f}' for k, x in q.items()), f'| value {val:.2f}')
    for a, v in (('1', '2'), ('1', '3'), ('3', '4')):
        if (v, m) in S and (a, m) in S:
            print(m, f'z{v} against z{a}, the same shapes:', ' '.join(f'{k} {(S[v, m][k] - x).mean():+.2f} +- {(S[v, m][k] - x).std() / len(x)**.5:.2f}' for k, x in S[a, m].items()))
print({f'z{v}': round(float(np.mean(x)), 2) for v, x in D.items() if len(x) == 2})
