"""EXP259: do the pair scores of arpair.py carry anything? Pairs where both beliefs are above .9: the score of the likely trial with the likely neighbour, against no neighbour and against the neighbour's other candidates.
Second look at pairs of two hidden trials (truth known, few).      usage: paircheck.py tag mouse"""
import sys
import numpy as np
O = '../../runs/exp256_order_v2/'
t, m = sys.argv[1:3]
G = 2748
z = np.load(O + f'arpair_{t}_{m}.npz')
ps = np.load(O + f'passes_r2_{m}.npz')
A = {k: [] for k in 'right_vs_none right_vs_wrong agree truth_right truth_agree'.split()}
for j in range(1, 5):
    g = lambda k: z[f'{k}{j}']
    n = np.arange(len(g('a')))
    hid = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
    gap = np.full(5 * G, -1)                                        # true trial of a gap, hidden trials only
    k = ps[f'post{j}'][hid, 3].argmax(1)
    gap[k * G + hid] = 4 * hid + 3
    for x, base, p, q, tr, no, me, other in ((g('bga'), g('bn'), g('pb'), g('pa'), g('tb'), g('ta'), g('b'), g('a')), (g('agb').transpose(0, 2, 1), g('an'), g('pa'), g('pb'), g('ta'), g('tb'), g('a'), g('b'))):
        # x [pair, neighbour's candidate, judged candidate]
        i, l = p.argmax(1), q.argmax(1)
        d = x[n, :, i] - base[n, i][:, None]                        # gain of the likely trial from every neighbour candidate
        rest = (d.sum(1) - d[n, l]) / (d.shape[1] - 1)
        ok = (p.max(1) > .9) & (q.max(1) > .9)
        A['right_vs_none'].append(d[n, l][ok]), A['right_vs_wrong'].append((d[n, l] - rest)[ok]), A['agree'].append((d.argmax(1) == l)[ok])
        # truth
        u, w = tr == gap[me][:, None], no == gap[other][:, None]
        ok = u.any(1) & w.any(1)
        dt = x[n, :, u.argmax(1)] - base[n, u.argmax(1)][:, None]
        A['truth_right'].append((dt[n, w.argmax(1)] - (dt.sum(1) - dt[n, w.argmax(1)]) / (d.shape[1] - 1))[ok]), A['truth_agree'].append((dt.argmax(1) == w.argmax(1))[ok])
for k, v in A.items():
    v = np.concatenate(v).astype(float)
    print(f'{k:16s} {v.mean():+.3f} +- {v.std() / max(len(v), 1) ** .5:.3f}  (n {len(v)})' + ('   chance 0.083' if 'agree' in k else ' nats'))
