"""EXP259: the whole Task 1 sequence. Follows the best chain of t1chain.py forwards and backwards with a beam, using every trial at most once per recording.

Position = place in the sequence, the same in all recordings; belief[r, position, trial of its character].
usage: t1seq.py [beam=48] [t=1.0] [seed_steps=14] [out=t1seq] [limit=6800] [drop=r,r2]     drop: recordings that take no part (to be judged afterwards)"""
import sys
import time
import numpy as np
import torch
from t1chain import load, extend, run, T, D
torch.set_num_threads(5)
opt = dict(q.split('=') for q in sys.argv[1:])
BEAM, t, LIM = int(opt.get('beam', 48)), float(opt.get('t', 1.)), int(opt.get('limit', 6800))
t0 = time.time()
L, C = load(t)
if 'drop' in opt:
    for r in map(int, opt['drop'].split(',')):
        C[r] = 0.
z = np.load(T + 'chain_test.npz')
k = int(z['tot'].argmax())
seed = torch.as_tensor(z['path'][k])
print('seed chain, evidence', round(float(z['tot'][k]), 1), seed.tolist(), flush=True)
LT = None


def follow(cur, al, used, count, n, back):
    """beam search from one state. used [8, 340, 20]: how much of every trial is taken; count [340]: how often a character was shown"""
    M = LT if back else L
    B = 1
    cur, al, used, count, tot = cur[None], al[None], used[None].clone(), count[None].clone(), torch.zeros(1)
    path, evs, als = [], [], []            # back pointers
    for s in range(n):
        ev, nb = torch.zeros(B, 340, 8), torch.zeros(B, 340, 8, 20)
        for r in range(8):
            rows = (cur[:, None] * 20 + torch.arange(20)).reshape(-1)
            x = M[r][rows].float().exp_().view(B, 20, 6800)
            y = torch.bmm(al[:, r][:, None], x)[:, 0].view(B, 340, 20)
            free = (1 - used[:, r]).clamp_min(.02)
            left = free.sum(2).clamp_min(1)
            y = y * free
            c = C[r] * C[r][cur][:, None]
            ev[:, :, r] = torch.log(c * y.sum(2) / left + 1 - c + 1e-3)
            y = y + .02 * free
            nb[:, :, r] = y / y.sum(2, keepdim=True)
        e = ev.sum(2) + torch.where(count >= 20, -50., 0.)
        e[torch.arange(B), cur] = -99
        v, i = (tot[:, None] + e).reshape(-1).topk(min(BEAM * 6, B * 340))
        b, h = i // 340, i % 340
        # different histories that end at the same character with the same beliefs are one hypothesis
        key = h * 1000 + (nb[b, h].argmax(2) * torch.tensor([1, 3, 7, 11, 13, 17, 19, 23])).sum(1)
        _, first = np.unique(key.numpy(), return_index=True)
        first = torch.as_tensor(np.sort(first)[:BEAM])
        b, h, v = b[first], h[first], v[first]
        path.append((b, h))
        evs.append(ev[b, h])
        cur, al, tot = h, nb[b, h], v
        used = used[b]
        used[torch.arange(len(b))[:, None], torch.arange(8)[None], h[:, None]] += al
        used.clamp_(max=1.)
        count = count[b]
        count[torch.arange(len(b)), h] += 1
        als.append(al)
        B = len(b)
        if (s + 1) % 200 == 0:
            q = tot.argmax()
            r_ = torch.stack([x[:min(len(x), 1)].mean(0) for x in evs[-100:]]).mean(0)
            print(f'  {"back" if back else "forward"} {s+1}: evidence per step by recording {np.round(r_.numpy(), 2).tolist()}, sum {float(r_.sum()):.2f} | characters shown 20 times {int((count[q] >= 20).sum())} | {time.time()-t0:.0f}s', flush=True)
            if float(r_.sum()) < float(opt.get('stop', 1.5)):
                print('  evidence too low: end of the block or lost')
                break
    q = int(tot.argmax())
    seq, E, A = [], [], []
    for (b, h), e, a in zip(path[::-1], evs[::-1], als[::-1]):
        seq.append(int(h[q])), E.append(e[q]), A.append(a[q])
        q = int(b[q])
    return seq[::-1], torch.stack(E[::-1]), torch.stack(A[::-1])


# lock the seed chain, then walk away from its end in both directions
al = torch.full((8, 20), 1 / 20)
for a, b in zip(seed[:-1], seed[1:]):
    _, nb = extend(L, C, a[None], al[None])
    al = nb[0, b]
used, count = torch.zeros(8, 340, 20), torch.zeros(340, dtype=torch.long)
last = seed[-1]
used[torch.arange(8), last] += al
count[last] += 1
f_seq, f_ev, f_al = follow(last, al, used, count, LIM, False)
for c, a in zip(f_seq, f_al):
    used[torch.arange(8), c] += a
    count[c] += 1
used.clamp_(max=1.)
LT = []
while L:
    LT.append(L.pop(0).T.contiguous())
b_seq, b_ev, b_al = follow(last, al, used, count, max(1, LIM - len(f_seq) - 1), True)
seq = np.array(b_seq[::-1] + [int(last)] + f_seq)
ev = torch.cat([b_ev.flip(0), torch.zeros(1, 8), f_ev]).numpy()
be = torch.cat([b_al.flip(0), al[None], f_al]).numpy()
np.savez(D + f"exp259_overnight/{opt.get('out', 't1seq')}.npz", seq=seq, ev=ev, belief=be.astype('f4'), start=len(b_seq))
n = np.bincount(seq, minlength=340)
print(f'sequence of {len(seq)} places | shows per character: min {n.min()} max {n.max()}, exactly 20: {(n == 20).sum()} | evidence per step {ev.sum(1).mean():.2f} | {time.time()-t0:.0f}s')
d = [np.diff(np.flatnonzero(seq == c)) for c in range(340)]
d = np.concatenate(d)
print('distance between two shows of the same character: percentiles 1/10/50/90/99', np.percentile(d, [1, 10, 50, 90, 99]).astype(int).tolist(), '(blocks of 340 would give a triangle around 340, at most 679)')
