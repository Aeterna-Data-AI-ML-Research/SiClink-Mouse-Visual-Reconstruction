"""EXP263: Task 3, mouse 2, rehearsal p2: how much does each further network add? Stored scores argap_{tag}_mice2.npz (ll1..ll4 [3297 trials, 160 listed places], hidden rehearsal trials last).
For a growing set of networks, weights are fitted on three recordings and judged on the fourth (share named right, bits = log2 probability of the true character among the listed places).
The order is greedy (the network that helps most on the fitting recordings is added next). Short, runs on the Mac in under a minute.      usage: ensemble.py [tag,tag,...]"""
import sys
import math
import numpy as np
import torch
from pathlib import Path
D, G, m = Path(__file__).resolve().parents[2] / 'runs/exp256_order_v2', 2748, 'mice2'
tags = sys.argv[1].split(',') if len(sys.argv) > 1 else 'cf0P,crfP,cf2P,crf2P,gf0,grf,k8f,k9f'.split(',')
torch.manual_seed(0)
torch.set_num_threads(3)
Z = []
for j in range(1, 5):
    gap = np.load(D / f'gaps_p2_{m}_{j}.npz')['gap'].astype(int)
    hid = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:549])
    true = (gap[G:] % G) == hid[:, None]
    ok = true.any(1)
    L = np.stack([np.load(D / f'argap_{t}_{m}.npz')[f'll{j}'][G:].sum(2) for t in tags], 2).astype('f4')
    assert L.shape[:2] == true.shape, (L.shape, true.shape)
    Z.append((torch.as_tensor(L[ok]), torch.as_tensor(true[ok])))
    if j == 1:
        print(f'recording 1: truth listed for {ok.mean():.3f} of {len(ok)} hidden trials; finite scores {np.isfinite(L).mean():.4f}')


def judge(s, true):
    lp = torch.logsumexp(s.masked_fill(~true, -1e9), 1) - torch.logsumexp(s, 1)
    return float(true[torch.arange(len(s)), s.argmax(1)].float().mean()), float(lp.mean()) / math.log(2), lp


def fit(cols, train):
    a = torch.full((len(cols),), -1.5, requires_grad=True)
    opt = torch.optim.Adam([a], lr=.05)
    for _ in range(250):
        loss = -sum(judge((L[:, :, cols] * a.exp()).sum(2), t)[2].sum() for L, t in train) / sum(len(t) for _, t in train)
        opt.zero_grad(); loss.backward(); opt.step()
    return a.detach().exp(), -float(loss)


single = []
for k in range(len(tags)):
    r = []
    for h in range(4):
        a, _ = fit([k], [Z[i] for i in range(4) if i != h])
        r.append(judge(Z[h][0][:, :, [k]].mul(a).sum(2), Z[h][1])[:2] + (float(a[0]),))
    single.append(np.mean(r, 0))
    print(f'   {tags[k]:7s} alone: named right {single[-1][0]:.4f}, bits {single[-1][1]:+.3f}, honest weight {single[-1][2]:.3f}')
print('growing set (greedy), judged on the recording left out:')
out = []
for h in range(4):
    train, cols, row = [Z[i] for i in range(4) if i != h], [], []
    while len(cols) < len(tags):
        best = max((fit(cols + [k], train)[1], k) for k in range(len(tags)) if k not in cols)
        cols.append(best[1])
        a, _ = fit(cols, train)
        row.append(judge((Z[h][0][:, :, cols] * a).sum(2), Z[h][1])[:2] + (float(a.sum()),))
    out.append(row)
    print(f'   left out {h + 1}: order ' + ' '.join(tags[k] for k in cols))
out = np.array(out).mean(0)
for i, (r, b, w) in enumerate(out):
    print(f'   {i + 1} networks: named right {r:.4f}, bits {b:+.3f}, sum of weights {w:.3f}' + ('' if i == 0 else f'   (step {b - out[i - 1][1]:+.3f} bits)'))
