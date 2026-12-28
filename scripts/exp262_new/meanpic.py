"""EXP262: the AVERAGE picture of the real shapes, and how much the shapes differ from each other place by place, read linearly from the responses (ridge from responses to a coarse picture and to line energy in four directions),
against sorts and programs read in the same way. 300 shapes x 20 trials make the average far more certain than a single shape. Control: check characters, measured against their own predictions.
A DIAGNOSIS on this computer, nothing is fed back.      usage: meanpic.py mouse"""
import sys
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from diag import load, D
from dec import data
T = '/tmp/siclink260/'; m = sys.argv[1]; d = load(m); P, q, L, lab, fam, ink = d['P'], d['q'], d['L'], d['lab'], d['fam'], d['ink']; rng = np.random.default_rng(0); N = 2748; u = np.load(D / f'up_e/lin_{m}.npz')
def tgt(X):
    X = X.astype('f4') / max(X.max(), 1); B = nd.gaussian_filter(X, (0, 2, 2)); a = B[:, 2::4, 2::4].reshape(len(X), -1); S = nd.gaussian_filter(X, (0, 1, 1)); gx, gy = np.gradient(S, axis=2), np.gradient(S, axis=1); e = []
    for th in (0, 45, 90, 135):                                          # direction of the LINE: 0 = lying line, 90 = standing line
        n = np.deg2rad(th + 90); r = np.maximum(gx * np.cos(n) + gy * np.sin(n), 0)**2; e.append(nd.gaussian_filter(r, (0, 4, 4))[:, 4::8, 4::8].reshape(len(X), -1))
    return np.concatenate([a] + [100 * x for x in e], 1)
bits = lambda j: np.unpackbits(np.asarray(d['bits'][np.sort(j)]), axis=1).reshape(-1, 64, 64); g, pr = {}, {}
zz = np.load(D / f'strokes_{m}.npz'); W, s_, c_ = zz['W'], zz['s'], zz['cl']; rw = np.r_[np.flatnonzero(lab <= 1), np.flatnonzero(lab == fam.index('rare'))]; a = np.flatnonzero(W[:29628] > 0)
def add(n, j): j = np.sort(j); g[n] = tgt(bits(j)); pr[n] = np.asarray(P[j])
add('characters, same strokes', rng.choice(a, 2000, replace=False, p=W[a] / W[a].sum())); add('rare, light', rng.choice(np.flatnonzero((lab == fam.index('rare')) & (ink < .18)), 2000, replace=False)); add('strokes out', rng.choice(np.flatnonzero((lab == fam.index('strokes out')) & (ink < .18)), 2000, replace=False))
for lay, cc in (('beside', [0]), ('above', [1]), ('framed', [4, 5, 6, 7, 8, 9])): jj = rw[np.flatnonzero(np.isin(c_, cc) & (s_ <= 9))]; add('light ' + lay, rng.choice(jj, min(len(jj), 1200), replace=False))
for pool, tag in (('poolpg2', '_pg2'), ('poolpg3', '_pg3'), ('poolpg4', '_pg4')): z = np.load(T + f'{pool}.npz')['images'][N:]; j = np.sort(rng.choice(len(z), 3000, replace=False)); g[pool] = tgt(z[j]); pr[pool] = (np.load(T + f'e_{m}_6{tag}.npz')['pred'][N:][j].astype('f4') @ u['lin'] + u['off']) @ L
X, Y = np.concatenate(list(pr.values())).astype('f8'), np.concatenate(list(g.values())).astype('f8'); mx, my = X.mean(0), Y.mean(0); C = (X - mx).T @ (X - mx) + len(X) * np.eye(300); B = np.linalg.solve(C, (X - mx).T @ (Y - my)); rd = lambda x: (x - mx) @ B + my
no = lambda n: rng.normal(size=(n, 300)); R = {k: rd(v + no(len(v))) for k, v in pr.items()}; real = rd(q); e = data(m, 6, '_famb', 300, .5, None, 'oofu'); ck, ckp = rd(e['Y'][e['held']].astype('f4') @ L), rd(e['P'][e['held']].astype('f4') @ L)
one = lambda k: 1 - ((g[k] - rd(pr[k] + no(len(pr[k]))))**2).sum(0) / ((g[k] - g[k].mean(0))**2).sum(0); r2 = one('characters, same strokes'); print(f'{m}: a single shape read from 20 trials: {np.median(r2[:256]):.2f} of the coarse picture, {np.median(r2[256:]):.2f} of the line energy')
print('   overall (average over all places): coarse ink | lying \\ standing / energy   [real, then groups]')
f = lambda x: f'{x[:, :256].mean():.4f} | ' + ' '.join(f'{x[:, 256 + 64 * i:320 + 64 * i].mean():.3f}' for i in range(4)); fs = lambda x: f'+-{x[:, :256].mean(1).std() / len(x)**.5:.4f}'
print(f'   {"REAL":26s} {f(real)}  {fs(real)}'); [print(f'   {k:26s} {f(v)}') for k, v in R.items()]; print(f'   {"check, measured":26s} {f(ck)}\n   {"check, predicted":26s} {f(ckp)}')
bias = (ck - ckp).mean(0); se = real.std(0) / 300**.5; t = lambda k: (real.mean(0) - R[k].mean(0)) / (se**2 + R[k].var(0) / len(R[k]) + (ck - ckp).var(0) / len(ck))**.5
for k in R: x = t(k); xb = (real.mean(0) - R[k].mean(0) - bias) / se; print(f'   {k:26s} average picture: difference in standard errors, mean square {np.mean(x[:256]**2):.1f} (line energy {np.mean(x[256:]**2):.1f}); spread between shapes real / group {real[:, :256].var(0).sum() / R[k][:, :256].var(0).sum():.2f}, energy {real[:, 256:].var(0).sum() / R[k][:, 256:].var(0).sum():.2f}')
print(f'   check characters, measured against predicted: mean square {np.mean((bias / ((ck - ckp).std(0) / len(ck)**.5))[:256]**2):.1f} (line energy {np.mean((bias / ((ck - ckp).std(0) / len(ck)**.5))[256:]**2):.1f}); spread measured / predicted {ck[:, :256].var(0).sum() / (ckp + (no(len(ckp)) @ B)).var(0)[:256].sum():.2f}')
big = lambda v, s: np.kron(np.clip(128 + v * s, 0, 255).astype('u1'), np.ones((8, 8), 'u1')); rows = []
for k in ['characters, same strokes', 'rare, light', 'poolpg2', 'poolpg3', 'poolpg4']: x = t(k); rows.append(np.concatenate([big(x[:256].reshape(16, 16), 20)] + [np.kron(big(x[256 + 64 * i:320 + 64 * i].reshape(8, 8), 20), np.ones((2, 2), 'u1')) for i in range(4)], 1))
av = lambda x: np.kron(np.clip(x[:256].reshape(16, 16) * 600, 0, 255).astype('u1'), np.ones((8, 8), 'u1')); top = np.concatenate([av(real.mean(0)), av(R['characters, same strokes'].mean(0)), av(R['poolpg2'].mean(0)), av(R['poolpg4'].mean(0)), av(ck.mean(0))], 1)
Image.fromarray(np.concatenate([top] + rows)).save(f'/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/meanpic_{m}.png')
