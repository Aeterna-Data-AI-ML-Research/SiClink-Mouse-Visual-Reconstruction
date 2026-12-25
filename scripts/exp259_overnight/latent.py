"""EXP259: is there a slow state that changes HOW a character is seen? Two candidates: the strength of the response (attention) and a shift of the picture on the retina (gaze).
For every known trial: how much more of its character's usual response it shows (gain), and how far it leans towards the response to the same character moved right / down (shift).
One trial is far too noisy for that, but the order is known: if the state is slow, the values of neighbouring trials (different characters) go together. Covariance by distance, control: random partners.
Uses only known trials.      usage: latent.py mouse"""
import sys
from pathlib import Path
import numpy as np
m = sys.argv[1]
sys.argv = ['t3gp.py', m, 'reh', 'g3h', 'none']
src = (Path(__file__).resolve().parent / 't3gp.py').read_text().split('# ---- unknown trials')[0]
exec(compile(src, 't3gp_head', 'exec'))

# ---- response to a moved picture: regression from pixels and edges
MOVE = 3


def feats(x):
    f = [gaussian_filter(x, (0, s, s))[:, 2::4, 2::4].reshape(G, -1) for s in (1.5, 3, 5)]
    b_ = gaussian_filter(x, (0, 1, 1))
    gy, gx = np.gradient(b_, axis=(1, 2))
    return f + [gaussian_filter((gx * np.cos(th) + gy * np.sin(th))**2, (0, 4, 4))[:, 4::8, 4::8].reshape(G, -1) * 3 for th in np.arange(4) * np.pi / 4]


f0 = feats(x)
norm = [(y.mean(0), y.std(), y.shape[1]**.5) for y in f0]
pack = lambda f: np.concatenate([(y - a) / b / c for y, (a, b, c) in zip(f, norm)], 1).astype('f8')
F0 = pack(f0)
sq = (F0**2).sum(1)
wid = np.median(sq[:, None] + sq - 2 * F0 @ F0.T)
kern = lambda A: np.exp(-((A**2).sum(1)[:, None] + sq - 2 * A @ F0.T).clip(0) / wid)
K0 = kern(F0)
r_ = K0.mean(1)
Kc = K0 - r_[:, None] - r_[None] + K0.mean()
sc = G / np.trace(Kc)
A = np.stack([Zw[cha == c].mean(0) for c in range(G)])
n_ = np.bincount(cha, minlength=G)
best = None
fold = np.random.default_rng(1).permutation(G) % 5
for s in (.3, 1., 3.):
    e = 0.
    for q in range(5):
        a, b = fold != q, fold == q
        e += ((A[b] - s * sc * Kc[np.ix_(b, a)] @ np.linalg.solve(s * sc * Kc[np.ix_(a, a)] + np.diag(1 / n_[a] / sig + .3), A[a]))**2).sum()
    if best is None or e < best[0]:
        best = e, s
s = best[1]
al = np.linalg.solve(s * sc * Kc + np.diag(1 / n_ / sig + .3), A)
say(f'pixel regression explains {1 - best[0] / (A**2).sum():.4f} of the averages (noise included)')


def moved(dy, dx):
    k = kern(pack(feats(np.roll(x, (dy, dx), (1, 2)))))
    return s * sc * ((k - k.mean(1, keepdims=True)) @ al)


BAS = {'gain': muw, 'right': (moved(0, MOVE) - moved(0, -MOVE)) / 2, 'down': (moved(MOVE, 0) - moved(-MOVE, 0)) / 2}
for k in ('right', 'down'):
    print(f'   energy of the response to a shift of {MOVE} pixels ({k}): {(BAS[k]**2).sum(1).mean():.3f}; of the usual response {(muw**2).sum(1).mean():.3f}')

# ---- values of every trial, joint least squares on the three directions of its character
Bc = np.stack([BAS[k] for k in BAS], 1)                                    # [G, 3, D]
Gm = np.einsum('gad,gbd->gab', Bc, Bc)
res = Zw - muw[cha]
pj = np.einsum('nd,nad->na', res, Bc[cha])                                 # projections of the residual
for a in range(4):
    k = rows[0] == a
    pj[k] -= pj[k].mean(0)
print('covariance of neighbours, as the variance of a slow state in units of (usual response, 3 pixels, 3 pixels):')
for d in (1, 2, 3, 5, 10, 20, 50, 200):
    num, z_ = [], []
    for a in range(4):
        k = np.flatnonzero(rows[0] == a)
        at = np.full(5 * G, -1)
        at[rows[1][k] * G + rows[2][k]] = k
        t = ST.get(d) if d <= FAR else steps(d)
        p, c = rows[1][k], rows[2][k]
        nb = t[p, c]
        u = np.where(nb >= 0, at[p * G + nb.clip(0)], -1)
        ok = u >= 0
        i, j_ = k[ok], u[ok]
        den = [(Gm[cha[i], q, q] * Gm[cha[j_], q, q]) for q in range(3)]
        num.append([(pj[i, q] * pj[j_, q]).sum() / den[q].sum() for q in range(3)])
        z_.append([(pj[i, q] * pj[j_, q]).sum() / np.sqrt(((pj[i, q] * pj[j_, q])**2).sum()) for q in range(3)])
    num, z_ = np.array(num), np.array(z_)
    print(f'   {d:3d} places apart: ' + '; '.join(f'{nm} {num[:, q].mean():+.4f} (z {z_[:, q].sum() / 2:+.1f})' for q, nm in enumerate(BAS)), flush=True)
rng = np.random.default_rng(0)
o = rng.permutation(len(cha))
print('   random partners:  ' + '; '.join(f'{nm} {(pj[:, q] * pj[o, q]).sum() / (Gm[cha, q, q] * Gm[cha[o], q, q]).sum():+.4f}' for q, nm in enumerate(BAS)))
