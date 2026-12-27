"""EXP263: Task 3, mouse 2, fourth readout test on the dumps of cloud/job95.sh: how much of the predicted difference BETWEEN PLACES is real?
The slopes of dumpfit3.py are dominated by the state of the trial, which is the same for all places. Here the mean over the listed places c is taken away first: y = x - c, delta_i = lam_i - c (square roots of counts).
If only a share s of a predicted difference is real, the right evidence is s y.delta - s^2/2 |delta|^2, not a (y.delta - |delta|^2 / 2): the penalty for places with large predicted differences has to shrink faster than the rest.
  ll+q      a * ll + b * |delta|^2 / 2                                (b > 0: penalty too large as it is)
  lq        a * y.delta - b * |delta|^2 / 2
  slopeK    slopes per direction (K directions of the largest differences), from the true places of the fitting recordings: sum s_k y_k d_k - s_k^2 d_k^2 / 2
Fitted on three recordings, judged on the fourth.                     usage: dumpfit4.py dir tag[,tag2]"""
import sys
import math
import numpy as np
import torch
from pathlib import Path
D, tags, m, G = Path(sys.argv[1]), sys.argv[2].split(','), 'mice2', 2748
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
REC = []
for j in range(1, 5):
    r = {}
    for t in tags:
        z = np.load(D / f'dump_{t}_{m}_{j}.npz')
        true = torch.as_tensor((z['gap'] % G) == z['hid'][:, None])
        ok = true.any(1)
        lam = 2 * (torch.as_tensor(z['lam'].astype('f4')).flatten(2)[ok].to(dev) + .375).sqrt()
        x = 2 * (torch.as_tensor(z['N'].astype('f4')).flatten(1)[ok].to(dev) + .375).sqrt()
        c = lam.mean(1, keepdim=True)
        ll = torch.as_tensor(z['ll'].astype('f4'))[ok].to(dev)
        r[t] = dict(d=lam - c, y=x - c[:, 0], ll=ll - ll.mean(1, keepdim=True))
        r['true'] = true[ok].to(dev)
    REC.append(r)
judge = lambda s, t: torch.logsumexp(s.masked_fill(~t, -1e9), 1) - torch.logsumexp(s, 1)


def add(name, ev):
    out = []
    for h in range(4):
        E = [torch.stack(e, 2) for e in ev(h)]
        sc = torch.cat(E).flatten(0, 1).std(0) + 1e-6
        o = [i for i in range(4) if i != h]
        A, T_ = torch.cat([E[i] for i in o]) / sc, torch.cat([REC[i]['true'] for i in o])
        w = torch.zeros(A.shape[2], device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn='strong_wolfe')
        def f():
            opt.zero_grad(); l = -judge(A @ w, T_).mean() + 1e-4 * (w**2).sum(); l.backward(); return l
        opt.step(f)
        with torch.no_grad():
            s, t = (E[h] / sc) @ w, REC[h]['true']
            out.append([float(t[torch.arange(len(s)), s.argmax(1)].float().mean()), float(judge(s, t).mean()) / math.log(2)] + (w / sc).tolist())
    v = np.array(out)
    print(f'   {name:16s} named right {v[:, 0].mean():.4f} ({" ".join(f"{a:.3f}" for a in v[:, 0])})   bits {v[:, 1].mean():+.3f} ({" ".join(f"{a:+.2f}" for a in v[:, 1])})   weights ' + ' '.join(f'{a:+.2f}' for a in v[:, 2:].mean(0)), flush=True)


at = lambda r, t: r[t]['d'][torch.arange(len(r['true'])), r['true'].float().argmax(1)]
SL = {}
for t in tags:
    Y, L = torch.cat([r[t]['y'] for r in REC]), torch.cat([at(r, t) for r in REC])
    print(f'{t}: share of the predicted difference that is real, all 390 numbers together: {float((Y * L).sum() / (L**2).sum()):.3f}; size of the difference of the true place |delta|^2 {float((L**2).sum(1).mean()):.1f}, of a listed place {float(np.mean([(float((r[t]["d"]**2).sum(2).mean())) for r in REC])):.1f}')
    p = (Y * L).view(-1, 5, 78)
    q = (L**2).view(-1, 5, 78)
    print('      by part of the window: ' + ' '.join(f'{float(a):.2f}' for a in p.sum((0, 2)) / q.sum((0, 2))) + ' | by recording: ' + ' '.join(f'{float((r[t]["y"] * at(r, t)).sum() / (at(r, t)**2).sum()):.2f}' for r in REC)
          + ' | units with the largest differences: ' + ' '.join(f'{float(a):.2f}' for a in (p.sum((0, 1)) / q.sum((0, 1)))[q.sum((0, 1)).argsort(descending=True)[:12]]), flush=True)
    for r in REC:
        r[t]['lin'], r[t]['quad'] = torch.einsum('nf,npf->np', r[t]['y'], r[t]['d']), .5 * (r[t]['d']**2).sum(2)
    add(f'{t} ll', lambda h: [[r[t]['ll']] for r in REC])
    add(f'{t} lin,quad', lambda h: [[r[t]['lin'], r[t]['quad']] for r in REC])
    add(f'{t} ll+quad', lambda h: [[r[t]['ll'], r[t]['quad']] for r in REC])
    for K in (10, 40, 120):
        for h in range(4):
            tr = [REC[i] for i in range(4) if i != h]
            S = sum(torch.einsum('npf,npg->fg', r[t]['d'], r[t]['d']) for r in tr)
            U = torch.linalg.eigh(S)[1].flip(1)[:, :K]
            y, l = torch.cat([r[t]['y'] for r in tr]) @ U, torch.cat([at(r, t) for r in tr]) @ U
            s = (y * l).sum(0) / (l**2).sum(0)
            if h == 0 and K == 40:
                print(f'      share that is real by direction (largest differences first): ' + ' '.join(f'{float(a):.2f}' for a in s[:24]), flush=True)
            s = s.clamp(0, 1.2)
            SL[t, K, h] = []
            for r in REC:
                dk, yk = r[t]['d'] @ U, r[t]['y'] @ U
                SL[t, K, h].append((torch.einsum('nk,npk->np', yk * s, dk) - .5 * (dk**2 * s**2).sum(2)))
        add(f'{t} slope{K}', lambda h: [[a] for a in SL[t, K, h]])
        add(f'{t} ll+q+slope{K}', lambda h: [[r[t]['ll'], r[t]['quad'], a] for r, a in zip(REC, SL[t, K, h])])
if len(tags) > 1:
    add('all ll', lambda h: [[r[t]['ll'] for t in tags] for r in REC])
    add('all ll+quad', lambda h: [[r[t][k] for t in tags for k in ('ll', 'quad')] for r in REC])
    # the average prediction of the two networks: differences that both predict are more real
    for r in REC:
        d = sum(r[t]['d'] for t in tags) / len(tags)
        y = sum(r[t]['y'] for t in tags) / len(tags)
        r['m'] = (torch.einsum('nf,npf->np', y, d), .5 * (d**2).sum(2))
    L = torch.cat([(sum(r[t]['d'] for t in tags) / len(tags))[torch.arange(len(r['true'])), r['true'].float().argmax(1)] for r in REC]); Y = torch.cat([sum(r[t]['y'] for t in tags) / len(tags) for r in REC])
    print(f'average of the networks: share that is real {float((Y * L).sum() / (L**2).sum()):.3f}, size {float((L**2).sum(1).mean()):.1f}')
    add('all ll+mean', lambda h: [[r[t]['ll'] for t in tags] + list(r['m']) for r in REC])
