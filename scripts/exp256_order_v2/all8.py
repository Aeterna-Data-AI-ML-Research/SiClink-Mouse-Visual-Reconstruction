import sys, time, numpy as np, torch
from combine import build; from slots import Solver; from real import load; from tok import G, C1; from nce import OUT, dev
fast, tag, iters = sys.argv[1], sys.argv[2], int(sys.argv[3]); names = [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5)]; t = time.time()
for n in names: build(fast, tag, *n.split('_'))
S = Solver([load(tag, r) for r in names], [(G, 4), (C1, 20)], extra=2748, ref=2)
for it in range(iters):
    S.step(damp=.3); p, j = S.links(); k = p[:4 * G]
    print(f'it {it+1} {time.time()-t:.0f}s links p>.5 {int((p>.5).sum())} p>.9 {int((p>.9).sum())} p>.99 {int((p>.99).sum())} of ~15400 | after training trials p>.5 {int((k>.5).sum())} p>.9 {int((k>.9).sum())} | sum of best {float(p.sum()):.0f}', flush=True)
np.savez(OUT / f'links_{tag}_all.npz', p=p.cpu().numpy(), j=j.cpu().numpy())
