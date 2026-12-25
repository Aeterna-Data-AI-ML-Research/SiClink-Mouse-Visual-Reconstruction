"""EXP257: outside check only. Compares the finished clean answers with the public v10 images and our earlier EXP243. Nothing here feeds back."""
import sys, numpy as np
from gallery import *
f = arg.get('file', 't1_clean')
z = np.load(OUT / f'{f}.npz'); g = z['images']; X2 = R / 'runs/exp252_neuroclip_t3'
v, o = np.load(X2 / 'v10_t1t2.npz'), np.load(X2 / 'ours_t1t2.npz')
pub = set('叿吅吙吢呇圭圲圸圼坓坔夶夼奀奻妅妟孖屸屾岄弜忎斦旲旵昍杄杍杕杲杳汖沝沯灴炏牪玨砳')
mine = set(z['chars'][300:]); print('of the 40 characters in v10', len(mine & pub), 'are found | only ours', ''.join(mine - pub), '| only v10', ''.join(pub - mine))
sys.path.insert(0, str(R / 'data/../')); U = []
for r, (m, s) in enumerate([(m, s) for m in M for s in range(1, 5)]):
    a = g[z['top'][r]] >= 128; b = v[f'task1_{m}_session{s}'] >= 128; c = o[f'task1_{m}_session{s}'] >= 128
    eq = lambda x, y: (x == y).all((1, 2)).mean(); U.append((eq(a, b), eq(c, b), eq(a, c)))
    p = z['post'][r].max(1); same = (a == b).all((1, 2)); print(m, s, f'same image as v10: clean {U[-1][0]:.3f}, old EXP243 {U[-1][1]:.3f} | certainty {p.mean():.3f}; where certain above .9 ({(p > .9).mean():.2f} of groups) same as v10 {same[p > .9].mean():.3f}, below {same[p <= .9].mean():.3f}')
print('mean', np.mean(U, 0).round(4))
