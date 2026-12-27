"""EXP262, research only: is there a unit whose spike counts jump from trial to trial far more than the others (found by arnet8.py diag=1: mouse 2, recording 4, one direction with 227 times the Poisson spread)?
Labelled training trials only. For every recording: the units with the largest spread of the count per trial relative to its mean, their share of zero trials, and how alike the counts of the four repeats of a character are.
usage: oddunit.py folder_with_ev_files"""
import sys
import numpy as np
from pathlib import Path
D = Path(sys.argv[1])
for m in ('mice2', 'mice1'):
    for j in range(1, 6):
        e = np.load(D / f'ev_{m}_{j}.npz')
        U, t, u, kind = int(e['units']), e['t'], e['u'], e['kind']
        n = len(t)
        c = np.zeros((n, U))
        r, k = np.nonzero(t >= 0)
        np.add.at(c, (r, u[r, k]), 1)
        tot = c.sum(1)
        out = []
        for what, sel in (('training', kind == 0), ('test', kind != 0)):
            if sel.sum() < 100:
                continue
            x = c[sel]
            mean, var = x.mean(0), x.var(0)
            fano = var / np.maximum(mean, 1e-9)
            o = np.argsort(-fano)[:4]
            out.append(f'{what} ({sel.sum()} trials, {tot[sel].mean():.0f} +- {tot[sel].std():.0f} spikes): ' + '; '.join(f'unit {i}: mean {mean[i]:.1f}, spread/mean {fano[i]:.1f}, zero in {np.mean(x[:, i] == 0):.2f}, max {x[:, i].max():.0f}' for i in o) + f' | median unit {np.median(fano):.2f}')
        print(f'{m}_{j}: ' + '\n          '.join(out), flush=True)
        if j < 5:
            i = int(np.argmax(c[kind == 0].var(0) / np.maximum(c[kind == 0].mean(0), 1e-9)))
            x = c[kind == 0][:, i]
            q = np.quantile(x, [.05, .25, .5, .75, .95, .99])
            print(f'          unit {i}: quantiles of the count per trial 5 / 25 / 50 / 75 / 95 / 99%: {q.round(0).tolist()}; share of all spikes {x.sum() / c[kind == 0].sum():.3f}', flush=True)
