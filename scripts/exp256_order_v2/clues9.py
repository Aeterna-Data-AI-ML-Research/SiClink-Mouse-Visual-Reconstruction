"""EXP264: state of a place predicted from half-window rests around it (features of clues8.py), for the rests of a trial in NB parts (5 parts of 50 ms as in the stored network predictions). Saves prediction and inverse covariance of what stays:
state9_{gaps}_{passes}_{mouse}_{recording}.npz (P [5 G, F], Vi, mean) and clue columns 0 state likelihood ratio with the character means, 1 the same from smoothed rests alone.
fine=1: the trial right before and right after is read in the same NB parts (the recording runs on without a gap, so the end of one trial and the start of the next belong together).
pop=K: instead of single units the K strongest shared directions of the units, in NB parts (nb=25: 10 ms), for the trial and its two neighbours.
usage: clues9.py mouse rec=1,2 [nb=5] [fill=] [tag=] [fine=1] [pop=6]"""
import sys, time
import numpy as np
from nce import OUT
from passchain import G
from clues7 import rests, sets
import clues8 as C8
t0 = time.time(); m = sys.argv[1]; opt = dict(nb='5', gaps='p2', passes='t2', rec='1,2,3,4', fill='', tag='', fine='0', pop='0'); opt.update(q.split('=') for q in sys.argv[2:]); hids, NB = sets(m, opt['gaps']), int(opt['nb'])
for j in [int(x) for x in opt['rec'].split(',')]:
    gap = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")['gap'].astype(int); n = len(gap); E, M, mean, xt, _ = rests(m, j, hids, opt['passes'], 2); Y, _, my, xy, _ = rests(m, j, hids, opt['passes'], NB); known = M.reshape(-1) > 0; F = E.shape[2]; E2, M2 = E, M
    if int(opt['pop']):
        nu = F // 2; e = Y.reshape(5 * G, nu, NB)[known]; K = int(opt['pop']); C = np.einsum('auk,avk->uv', e, e); d = np.sqrt(np.diag(C)) + 1e-6; U = (np.linalg.eigh(C / d / d[:, None])[1][:, ::-1][:, :K] / d[:, None]).astype('f4') * 30
        pr = lambda q: np.einsum('...uk,uf->...fk', q.reshape(q.shape[:-1] + (nu, NB)), U).reshape(q.shape[:-1] + (K * NB,)); Y, my, xy = pr(Y), pr(my), pr(xy)
    Y2 = Y
    if opt['fill']:
        z = np.load(OUT / f"gaps_{opt['fill']}_{m}_{j}.npz"); g2, p2 = z['gap'].astype(int), z['p'].astype('f4'); assert len(g2) == n; p2 = np.where(p2 > .1, p2, 0); num, den = np.zeros((5 * G, F), 'f4'), np.zeros(5 * G, 'f4'); i, k = np.nonzero(p2); g_ = g2[i, k]
        np.add.at(num, g_, (xt[i] - mean[g_ % G]) * p2[i, k][:, None]); np.add.at(den, g_, p2[i, k]); den = den.clip(0, 1); add = (~known) & (den > .1); E2, M2 = E.reshape(5 * G, -1).copy(), M.reshape(-1).copy(); E2[add] = num[add] / den[add][:, None]; M2[add] = den[add]; E2, M2 = E2.reshape(5, G, F), M2.reshape(5, G)
        nY = np.zeros((5 * G, Y.shape[2]), 'f4'); np.add.at(nY, g_, (xy[i] - my[g_ % G]) * p2[i, k][:, None]); Y2 = Y.reshape(5 * G, -1).copy(); Y2[add] = nY[add] / den[add][:, None]; Y2 = Y2.reshape(Y.shape)
    near, far, car = C8.features(E2, M2, mean); fr = np.zeros((5, G, 2 * Y.shape[2]), 'f4'); D_ = Y.shape[2]
    for p, ch in C8.CH: fr[p, ch[1:], :D_] = Y2[p, ch[:-1]] * M2[p, ch[:-1]][:, None]; fr[p, ch[:-1], D_:] = Y2[p, ch[1:]] * M2[p, ch[1:]][:, None]
    fr = fr.reshape(5 * G, -1)
    out = np.zeros((n, gap.shape[1], 2), 'f4'); info = []; tm = np.tile(my, (5, 1)); sv = {}
    for c, S_ in enumerate((np.concatenate([near, far, car], 1), far) if opt['fine'] == '0' else (np.concatenate([near, far, car, fr], 1), fr)):
        P, Vi, s, l = C8.ridge(S_, Y, known, (3000., 10000., 30000., 100000.)); info += [round(float(s), 4), l]; Q = P @ Vi; b = -.5 * (Q * P).sum(1) - (tm * Q).sum(1); sv[f'P{c}'], sv[f'Vi{c}'] = P.astype('f2'), Vi
        for a in range(0, n, 512): out[a:a + 512, :, c] = np.einsum('nf,ngf->ng', xy[a:a + 512], Q[gap[a:a + 512]]) + b[gap[a:a + 512]]
    np.save(OUT / f"clue9{opt['tag']}_{opt['gaps']}_{opt['passes']}_{m}_{j}.npy", out); np.savez(OUT / f"state9{opt['tag']}_{opt['gaps']}_{opt['passes']}_{m}_{j}.npz", mean=my, **sv); print(f'{m} recording {j}: all features, ridge, smoothed only, ridge {info} | {time.time() - t0:.0f}s', flush=True)
