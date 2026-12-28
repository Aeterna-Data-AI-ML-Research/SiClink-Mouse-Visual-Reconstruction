"""EXP268: do the wrongly placed hidden trials sit in particular brain states? For every hidden rehearsal trial: state of the known trials around its true place (10 on each side):
rate = mean spikes per trial; sync = variance / mean of the summed spikes of all units in 10 ms bins after the usual time course is taken away (large = units rise and fall together);
slow = share of the variance of trial totals around that is shared with the direct neighbour. Share named right by quarter of each.     usage: statefail.py mouse DECODE"""
import sys
import numpy as np
sys.path.insert(0, '../exp256_order_v2')
from nce import OUT
from passchain import G
from clues6 import CH
from clues7 import sets
D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'; m, dec = sys.argv[1:3]; nu = {'mice1': 134, 'mice2': 78}[m]; H = sets(m, 'p2'); Jn = np.load(OUT / 'joint_g3r.npz'); nm = [str(x) for x in Jn['names']]; R = []
for j in range(1, 5):
    d = np.load(D + f'train/{m}/session{j}.npz'); tp, s, tg = d['trial_ptr'], d['spike_samples'].astype('i8'), d['target']; nt = len(tp) - 1; tr = np.repeat(np.arange(nt), np.diff(tp))
    P = np.zeros((nt, 25), 'f4'); np.add.at(P, (tr, np.minimum(s // 300, 24)), 1); tot = P.sum(1); Pr = P - P.mean(0); o = np.argsort(tg, kind='stable').reshape(G, 4)
    post = np.load(OUT / f'passes_t2_{m}.npz')[f'post{j}']; ps, sure = post.argmax(2), post.max(2) > .8; sure[H[j], 3] = False; at = -np.ones(5 * G, int); c, r = np.nonzero(sure); at[ps[c, r] * G + c] = o[c, r]
    t = np.full(5 * G, -1); seq = []; a = 0
    for p, ch in CH: t[p * G + ch] = a + np.arange(len(ch)); seq.append(at[p * G + ch]); a += len(ch)
    seq = np.concatenate(seq); h = H[j]; tru = Jn['post'][nm.index(f'{m}_{j}')][h, 3].argmax(1) * G + h; z = np.load(OUT / f'gaps_{dec}_{m}_{j}.npz'); g = z['gap'].astype(int)[G:]; p = z['p'][G:]; ok = (g[np.arange(len(g)), p.argmax(1)] % G) == h
    for i, k in enumerate(t[tru]):
        w = seq[max(0, k - 10):k + 11]; w = w[w >= 0]
        if len(w) < 6: continue
        R.append((ok[i], tot[w].mean(), Pr[w].var(1).mean() / P[w].mean(), tot[w].std() / tot[w].mean(), j))
R = np.array(R); r = R[:, 0]
for name, col in (('spikes per trial around', 1), ('units rising and falling together (10 ms)', 2), ('swing of the trial totals around', 3)):
    q = np.quantile(R[:, col], [.1, .25, .5, .75, .9]); b = np.searchsorted(q, R[:, col]); print(f'{m} {dec} by {name}: ' + ', '.join(f'{100 * r[b == i].mean():.0f}% ({(b == i).sum()})' for i in range(6)) + f' | cut points {np.round(q, 2)}')
for j in range(1, 5): k = R[:, 4] == j; print(f'  recording {j}: right {100 * r[k].mean():.0f}%, spikes {R[k, 1].mean():.0f}, together {R[k, 2].mean():.2f}, swing {R[k, 3].mean():.3f}')
