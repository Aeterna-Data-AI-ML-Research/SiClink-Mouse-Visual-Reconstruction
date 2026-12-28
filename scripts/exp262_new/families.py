"""EXP262: which families of images explain the real new shapes? A DIAGNOSIS: nothing goes back into a model or a drawing. Runs on this computer only.
Evidence of a family for one shape = average likelihood of its response over the images of the family. Shares of the families = mixture weights with the best total evidence (EM).
Control: the 343 check characters (the models never saw them, their own image is left out), 5 repeats, against the real shapes with 5 of their 20 repeats.
usage: families.py mouse temperature5 temperature20"""
import sys
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4')
from dec import T, data
m, t5, t20, M = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), 300
rng = np.random.default_rng(0)
d = data(m, 6, '_famb', M, .5, None, 'oofu')
kind, z = np.load(T / 'pool.npz')['kind'].copy(), np.load(T / 'fampool.npz')
fam, names = z['fam'][2748:], [str(k) for k in z['names']]
e, b, f = np.load(T / f'e_{m}_6_fam.npz'), np.load(T / f'e_{m}_6_famb.npz'), np.load(T / f'f_{m}_6.npz')
P2 = e['pred'].astype('f4') @ d['lin'] + d['off']
print(f'{m}: the known characters predicted in both runs differ by {np.abs(P2[:2748] - d["P"][:2748]).mean():.4f} (spread {d["P"][:2748].std():.2f})')
X2 = P2[2748:]
kind[d['held']] = 9
F = {'known characters': d['P'][kind == 0], 'other characters of the font': d['P'][kind == 1], 'two halves': d['P'][kind == 2], 'random strokes': d['P'][kind == 3]}
F.update({k: X2[fam == i] for i, k in enumerate(names)})
if (T / f'e_{m}_6_fam2.npz').exists():                                               # Tangut, Khitan, Nushu, Chu Nom (fampool2.py)
    z2, P3 = np.load(T / 'fampool2.npz'), np.load(T / f'e_{m}_6_fam2.npz')['pred'].astype('f4') @ d['lin'] + d['off']
    assert np.abs(P3[:2748] - d['P'][:2748]).mean() < 1e-2
    F.update({str(k): P3[z2['fam'] == i] for i, k in enumerate(z2['names'])})
N, old = list(F), 4
W = b['W']
P0 = b['pred'].astype('f4') @ W
c = P0[:2748].mean(0)
U = np.linalg.eigh(np.cov((P0[::3] - c).T))[1]
U = np.ascontiguousarray(U[:, ::-1][:, :M])
te = f['te'].astype('f4') @ W
assert np.abs((te.mean(1) - c) @ U - d['Q']).max() < 1e-2                          # the same directions as in data()
q5 = (np.stack([te[i, rng.permutation(20)[:5]].mean(0) for i in range(len(te))]) - c) @ U


def evidence(q, K, t):
    S = t * (d['H'] @ d['H'].T + np.diag(d['noise']**2 / K)).astype('f8')
    L = np.linalg.cholesky(np.linalg.inv(S)).astype('f4')
    y, r = q @ L, []
    for k in N:
        x = F[k] @ L
        r.append(logsumexp(y @ x.T - .5 * (x**2).sum(1), 1) - np.log(len(x)))
    return np.stack(r, 1)


def em(E, use):
    w = np.full(len(N), 1e-300)
    w[use] = 1 / len(use)
    for _ in range(600):
        r = E + np.log(w)
        s = logsumexp(r, 1, keepdims=True)
        w = np.exp(r - s).mean(0).clip(1e-300)
    return w, s[:, 0]


R = {}
for name, q, K, t in (('check, 5 repeats', d['Y'][d['held']], 5, t5), ('real, 5 repeats', q5, 5, t5), ('real, 20 repeats', d['Q'], 20, t20)):
    E = evidence(q, K, t)
    w0, s0 = em(E, np.arange(old))
    w1, s1 = em(E, np.arange(len(N)))
    g = np.random.default_rng(1).integers(0, len(E), (30, len(E)))
    sd = np.std([em(E[i], np.arange(len(N)))[0] for i in g], 0)
    R[name] = (w0, w1, sd, E)
    a = (s1 - s0) / np.log(2)
    print(f'{m} {name}: all families together give {a.mean():+.3f} +- {a.std() / len(a)**.5:.3f} bits per shape more than the four of the practice set')
print(f'{m} share of the family in %'.ljust(46) + ''.join(k.rjust(26) for k in R))
for i, k in enumerate(N):
    o = ''
    for w0, w1, sd, _ in R.values():
        o += ((f'{100 * w0[i]:.0f} -> ' if i < old else '') + f'{100 * w1[i]:.1f} +- {100 * sd[i]:.1f}').rjust(26)
    print(k.ljust(46) + o)
np.savez(f'/tmp/siclink262/families_{m}_20.npz', names=np.array(N), **{f'E{i}': v[3] for i, v in enumerate(R.values())})
