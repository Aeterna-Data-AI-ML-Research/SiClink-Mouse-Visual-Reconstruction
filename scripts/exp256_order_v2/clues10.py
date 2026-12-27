"""EXP264: does the SIZE of the swings of a trial fit the place? The state of the brain changes not only the usual rate but how far trials stray from it. Same recipe as clues8.py with squared rests as target:
V = clip(rest^2) - usual size of the unit; predicted from the rests and the squared rests of the trials around the place; Gaussian evidence with the full covariance of what stays.
columns 0: squared rests given the state; 1: rests predicted from the squared rests around (what the rests around do not say already).      usage: clues10.py mouse rec=1,2 [nbin=1] [fill=] [tag=]  -> clueV{tag}_..."""
import sys, time
import numpy as np
from nce import OUT
from passchain import G
from clues7 import rests, sets
import clues8 as C8
t0 = time.time(); m = sys.argv[1]; opt = dict(nbin='1', gaps='p2', passes='t2', rec='1,2,3,4', fill='', tag=''); opt.update(q.split('=') for q in sys.argv[2:]); hids, NB = sets(m, opt['gaps']), int(opt['nbin'])
for j in [int(x) for x in opt['rec'].split(',')]:
    gap = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")['gap'].astype(int); n = len(gap); E, M, mean, xt, _ = rests(m, j, hids, opt['passes'], NB); known = M.reshape(-1) > 0; F = E.shape[2]; e = E.reshape(5 * G, -1)
    s2 = (e[known]**2).mean(0); C = 9 * s2; V = np.minimum(e**2, C); vm = V[known].mean(0); vs = V[known].std(0) + 1e-6; V = (V - vm) / vs * known[:, None]; E2, M2, V2 = E, M, V.reshape(E.shape).astype('f4')
    if opt['fill']:
        z = np.load(OUT / f"gaps_{opt['fill']}_{m}_{j}.npz"); g2, p2 = z['gap'].astype(int), z['p'].astype('f4'); p2 = np.where(p2 > .1, p2, 0); num, nuv, den = np.zeros((5 * G, F), 'f4'), np.zeros((5 * G, F), 'f4'), np.zeros(5 * G, 'f4'); i, k = np.nonzero(p2); g_ = g2[i, k]; r = xt[i] - mean[g_ % G]
        np.add.at(num, g_, r * p2[i, k][:, None]); np.add.at(nuv, g_, (np.minimum(r**2, C) - vm) / vs * p2[i, k][:, None]); np.add.at(den, g_, p2[i, k]); den = den.clip(0, 1); add = (~known) & (den > .1); E2, V2, M2 = e.copy(), V2.reshape(5 * G, -1).copy(), M.reshape(-1).copy()
        E2[add] = num[add] / den[add][:, None]; V2[add] = nuv[add] / den[add][:, None]; M2[add] = den[add]; E2, V2, M2 = E2.reshape(5, G, F), V2.reshape(5, G, F), M2.reshape(5, G)
    a, b = C8.features(E2, M2, mean), C8.features(V2, M2, mean); info = []; out = np.zeros((n, gap.shape[1], 2), 'f4'); tm = np.tile(mean, (5, 1)); Y = V.reshape(E.shape).astype('f4')
    P, Vi, s, l = C8.ridge(np.concatenate([a[0], a[1], b[0], b[1]], 1), Y, known, (3000., 10000., 30000., 100000.)); info += [round(float(s), 4), l]; Q = P @ Vi; b0 = -.5 * (Q * P).sum(1)
    for q in range(0, n, 256): g = gap[q:q + 256]; r = xt[q:q + 256, None] - mean[g % G]; out[q:q + 256, :, 0] = ((np.minimum(r**2, C) - vm) / vs * Q[g]).sum(2) + b0[g]
    P0, _, s0, _ = C8.ridge(np.concatenate(a, 1), E, known, (10000., 30000., 100000.)); P1, Vi, s1, l = C8.ridge(np.concatenate(a + b[:2], 1), E, known, (10000., 30000., 100000.)); info += [round(float(s0), 4), round(float(s1), 4), l]; Q = P1 @ Vi; b0 = -.5 * (Q * P1).sum(1) - (tm * Q).sum(1)
    for q in range(0, n, 512): out[q:q + 512, :, 1] = np.einsum('nf,ngf->ng', xt[q:q + 512], Q[gap[q:q + 512]]) + b0[gap[q:q + 512]]
    np.save(OUT / f"clueV{opt['tag']}_{opt['gaps']}_{opt['passes']}_{m}_{j}.npy", out); print(f'{m} recording {j}: squared rests explained {info[0]} (ridge {info[1]:g}); rests explained by the rests around {info[2]}, with their squares {info[3]} (ridge {info[4]:g}) | {time.time() - t0:.0f}s', flush=True)
