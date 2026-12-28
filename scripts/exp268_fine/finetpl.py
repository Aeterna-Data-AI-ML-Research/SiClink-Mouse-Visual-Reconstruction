"""EXP268 (Dec 28): does the fine timing of a character's response, read from templates built over ALL four recordings of a mouse, name a single trial better than the counts do?
Known trials only (training files), leave one out: a trial of recording j is judged against the Poisson templates of all 2,748 characters; its own character's template leaves the trial out.
Template of a character, unit u, bin t: counts summed over its other known trials in the four recordings (gain of the unit per recording divided out), shrunk towards
"the unit's count for this character x the unit's usual time course" with strength alpha (alpha = inf: timing carries nothing special to the character).
Printed: bits about the character (log2 2748 + mean log2 P(true)), share named right, by bin width and alpha, each at its best temperature fitted on half of the trials and judged on the other half.
usage: finetpl.py mouse [rec=1] [n=1500] [bins=1,2,5,10,25,50]"""
import sys, time
import numpy as np
import torch
D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'; G = 2748; t0 = time.time()
m = sys.argv[1]; opt = dict(rec='1', n='1500', bins='1,2,5,10,25,50', alphas='inf,30,10,3,1'); opt.update(q.split('=') for q in sys.argv[2:]); nu = {'mice1': 134, 'mice2': 78}[m]; J = int(opt['rec'])
torch.set_num_threads(4)


def load(j, NB):
    d = np.load(D + f'train/{m}/session{j}.npz'); tp, u, s = d['trial_ptr'], d['unit_index'].astype('i8'), d['spike_samples'].astype('i8'); nt = len(tp) - 1
    X = np.zeros((nt, nu * NB), 'f4'); np.add.at(X, (np.repeat(np.arange(nt), np.diff(tp)), u * NB + np.minimum(s * NB // 7500, NB - 1)), 1)
    gp = d['group_ptr']; tg = np.repeat(d['target'], np.diff(gp)) if len(d['target']) != nt else d['target']; o = np.argsort(tg, kind='stable'); return X[o].reshape(G, 4, nu, NB)


rng = np.random.default_rng(3); pick = rng.permutation(G * 4)[:int(opt['n'])]; pc, pr = pick // 4, pick % 4
for NB in [int(b) for b in opt['bins'].split(',')]:
    X = {j: load(j, NB) for j in range(1, 5)}                                        # [G, 4, nu, NB]
    g = np.stack([X[j].sum((0, 1, 3)) for j in range(1, 5)]); g = g / g.mean(0)        # gain of a unit per recording [4, nu]
    S = sum(X[j].sum(1) for j in range(1, 5)); W = (4 * g.sum(0))[None, :, None]       # summed counts [G, nu, NB], summed exposure
    x = X[J][pc, pr]; gj = g[J - 1][None, :, None]                                     # the judged trials [n, nu, NB]
    shape = S.sum(0) / S.sum(0).sum(1, keepdims=True)                                  # usual time course of a unit [nu, NB]
    for al in opt['alphas'].split(','):
        a = np.inf if al == 'inf' else float(al)

        def lam(S_, W_):                                                               # template rate for recording J
            tot = S_.sum(2, keepdims=True); r0 = (tot + .5 * W_.mean() * S.sum((0, 2))[None, :, None] / (W.mean() * G)) / (W_ + .5 * W_.mean())    # count of the unit for this character, lightly shrunk to the unit's mean
            prior = r0 * shape[None]
            if not np.isfinite(a): return gj * prior
            return gj * (S_ + a * prior) / (W_ + a)
        L = lam(S, W).reshape(G, -1); xf = torch.as_tensor(x.reshape(len(x), -1)); ll = (xf @ torch.as_tensor(np.log(L + 1e-9)).T).numpy() - L.sum(1)[None]
        Lo = lam(S[pc] - x, W - gj).reshape(len(x), -1); ll[np.arange(len(x)), pc] = (x.reshape(len(x), -1) * np.log(Lo + 1e-9)).sum(1) - Lo.sum(1)                 # own character: the trial left out
        ll = torch.as_tensor(ll, dtype=torch.float64); h = np.arange(len(x)) % 2 == 0; out = []
        for fit, test in ((h, ~h), (~h, h)):
            best = max((float(torch.log_softmax(ll[fit] * T, 1)[np.arange(fit.sum()), pc[fit]].mean()), T) for T in (.15, .2, .3, .4, .5, .65, .8, 1.))[1]
            lp = torch.log_softmax(ll[test] * best, 1); out.append((lp[np.arange(test.sum()), pc[test]].numpy() / np.log(2), (lp.argmax(1).numpy() == pc[test]), best))
        b = np.concatenate([o[0] for o in out]); r = np.concatenate([o[1] for o in out])
        print(f'{m} rec {J} bins of {250 // NB:3d} ms, alpha {al:>3s}: bits {np.log2(G) + b.mean():.3f} +- {b.std() / len(b)**.5:.3f}, named right {100 * r.mean():.1f}%, temperature {out[0][2]}, {out[1][2]} | {time.time() - t0:.0f}s', flush=True)
