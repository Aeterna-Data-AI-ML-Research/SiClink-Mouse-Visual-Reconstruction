"""EXP262: are the real shapes more ALIKE than any program makes them (matched ink, matched size, matched number of strokes)? Simple traits read linearly from the responses (ridge, fitted on characters, rare characters and all programs):
ink, ink of each half and of the middle, width and height of the ink box, lying / standing / falling line energy, number of white areas closed in. Mean and TRUE spread between shapes (spread of the reading minus its error), real against every sort.
A DIAGNOSIS on this computer, nothing is fed back.      usage: spread.py mouse"""
import sys, importlib
import numpy as np
from scipy import ndimage as nd
from diag import load, D
T = '/tmp/siclink260/'; m = sys.argv[1]; d = load(m); P, q, L, lab, fam, ink = d['P'], d['q'], d['L'], d['lab'], d['fam'], d['ink']; rng = np.random.default_rng(0); u = np.load(D / f'up_e/lin_{m}.npz')
NAMES = ['ink', 'ink left', 'ink right', 'ink top', 'ink bottom', 'ink middle', 'width', 'height', 'lying', 'standing', 'falling /', 'falling \\', 'closed areas', 'line length']
def traits(X):
    b = X >= 128; o = []; f = X.astype('f4') / 255; s = nd.gaussian_filter(f, (0, 1, 1)); gx, gy = np.gradient(s, axis=2), np.gradient(s, axis=1); e = [(np.maximum(gx * np.cos(np.deg2rad(t + 90)) + gy * np.sin(np.deg2rad(t + 90)), 0)**2).mean((1, 2)) * 100 for t in (0, 90, 45, 135)]; er = np.array([(b & ~nd.binary_erosion(b, np.ones((1, 3, 3)))).mean((1, 2))])[0]
    for x in b: r, c = np.flatnonzero(x.any(1)), np.flatnonzero(x.any(0)); o.append((x.mean(), x[:, :32].mean(), x[:, 32:].mean(), x[:32].mean(), x[32:].mean(), x[20:44, 20:44].mean(), np.ptp(c) + 1, np.ptp(r) + 1, nd.label(~x)[1] - 1))
    o = np.array(o); return np.c_[o[:, :8], np.array(e).T, o[:, 8], er]
bits = lambda j: np.unpackbits(np.asarray(d['bits'][np.sort(j)]), axis=1).reshape(-1, 64, 64) * np.uint8(255); g, pr = {}, {}; W = np.load(D / f'strokes_{m}.npz')['W'][:29628]; a = np.flatnonzero(W > 0)
def add(n, j): j = np.sort(j); g[n] = traits(bits(j)); pr[n] = np.asarray(P[j])
add('characters, same strokes', rng.choice(a, 1500, replace=False, p=W[a] / W[a].sum())); add('ordinary table characters', rng.choice(np.flatnonzero((lab <= 1)), 1500, replace=False)); add('rare, light', rng.choice(np.flatnonzero((lab == fam.index('rare')) & (ink < .19)), 1500, replace=False))
for pool, tag, mod in (('poolpg2', '_pg2', 'programs2'), ('poolpg3', '_pg3', 'programs3'), ('poolpg4', '_pg4', 'programs4')):
    zz = np.load(T + f'{pool}.npz'); X, code = zz['images'][2748:], zz['code'][2748:]; Q = (np.load(T + f'e_{m}_6{tag}.npz')['pred'][2748:].astype('f4') @ u['lin'] + u['off']) @ L; PR = importlib.import_module(mod).PROG
    for w_ in (('chr', 'cmp', 'smp', 'whole') if mod == 'programs3' else ('lr', 'tb', 'fr') if mod == 'programs2' else ('box', 'gw')): k = np.flatnonzero(np.isin(code, [p for p, x in enumerate(PR) if w_ in x])); k = rng.choice(k, min(len(k), 1000), replace=False); g[f'{mod[8:]} {w_}'] = traits(X[k]); pr[f'{mod[8:]} {w_}'] = Q[k]
X, Y = np.concatenate(list(pr.values())).astype('f8'), np.concatenate(list(g.values())).astype('f8'); mx, my = X.mean(0), Y.mean(0); C = (X - mx).T @ (X - mx) + len(X) * np.eye(300); B = np.linalg.solve(C, (X - mx).T @ (Y - my)); rd = lambda x: (x - mx) @ B + my
tot = Y.std(0); se = np.sqrt((B**2).sum(0)); sig = lambda x: np.sqrt(np.maximum(rd(x).var(0) - se**2, 0)); real = rd(q); sr = np.sqrt(np.maximum(real.var(0) - se**2, 0)); boot = np.array([np.sqrt(np.maximum(rd(q[rng.integers(0, 300, 300)]).var(0) * 300 / 299 - se**2, 0)) for _ in range(60)]).std(0)
print(f'{m}: trait (share of its variation that 20 trials show) | real mean, spread between shapes +- error | the same readable spread for: ' + ', '.join(pr))
S = {k: np.sqrt(np.maximum(rd(v).var(0), 0)) for k, v in pr.items()}; M = {k: rd(v).mean(0) for k, v in pr.items()}
for i, n in enumerate(NAMES): print(f'   {n:13s} ({1 - np.mean((Y[:, i] - rd(X)[:, i])**2) / tot[i]**2:.2f}) mean {real[:, i].mean():6.3f}, spread {sr[i]:.4f} +- {boot[i]:.4f} | spread ' + ' '.join(f'{S[k][i] / max(sr[i], 1e-9):4.2f}' for k in pr) + ' | mean shift/spread ' + ' '.join(f'{(M[k][i] - real[:, i].mean()) / max(sr[i], 1e-9):+4.1f}' for k in pr))
