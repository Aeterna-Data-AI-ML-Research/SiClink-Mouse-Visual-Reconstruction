"""EXP264: where does the information about the place of a hidden trial come from? Gaussian evidence over ALL open places (not only the 160 listed), one source at a time and summed, each with its best single weight.
sources: H character average; S state of the trials around (rests predicted by clues8 features, two halves); A after-effect of the character before; bits = log2(number of open places) + mean log2 probability of the true place's character.   usage: where.py mouse"""
import sys
import numpy as np
from scipy.special import logsumexp
from nce import OUT
from passchain import G
from clues7 import rests, sets
import clues8 as C8
m = sys.argv[1]; hids = sets(m, 'p2'); J = np.load(OUT / 'joint_g3r.npz'); nm = [str(x) for x in J['names']]
for j in (1, 4) if len(sys.argv) < 3 else (int(sys.argv[2]),):
    E, M, mean, xt, _ = rests(m, j, hids, 't2', 2); known = M.reshape(-1) > 0; F = E.shape[2]; z = np.load(OUT / f'gaps_p2_{m}_{j}.npz'); op = np.sort(z['open'].astype(int)) if z['open'].dtype != bool else np.nonzero(z['open'].reshape(-1))[0]; h = hids[j]; x = xt[G:]; tp = J['post'][nm.index(f'{m}_{j}')][h, 3].argmax(1); tru = tp * G + h
    near, far, car = C8.features(E, M, mean); L = {}; m0 = mean.mean(0); C = mean[op % G] - m0; R0 = E.reshape(5 * G, -1)[known]; V = R0.T @ R0 / len(R0); Vi = np.linalg.inv(.95 * V + .05 * np.diag(np.diag(V))); L['character'] = (x - m0) @ Vi @ C.T - .5 * ((C @ Vi) * C).sum(1)
    for name, S in (('state around', np.concatenate([near, far], 1)), ('direct neighbours only', near), ('smoothed only', far), ('character before', car)):
        P, Vi, s, l = C8.ridge(S, E, known, (3000., 10000., 30000., 100000.)); P = P[op]; L[name] = (x - m0) @ Vi @ P.T - .5 * ((P @ Vi) * P).sum(1) - ((C @ Vi) * P).sum(1)
    L['character + state'] = L['character'] + L['state around']; L['character + state + before'] = L['character + state'] + L['character before']; hit = op[None] == tru[:, None]; ok = hit.any(1); say = []
    for k, v in L.items():
        best = max((float((logsumexp(np.where(hit[ok], w * v[ok], -np.inf), 1) - logsumexp(w * v[ok], 1)).mean() / np.log(2) + np.log2(len(op))), w) for w in (.1, .2, .3, .4, .5, .65, .8, 1.)); say.append(f'{k} {best[0]:.2f} (weight {best[1]}, right {100 * (v[ok].argmax(1) == hit[ok].argmax(1)).mean():.1f}%)')
    print(f'{m} recording {j}, {len(op)} open places, {ok.sum()} trials: ' + '; '.join(say), flush=True)
