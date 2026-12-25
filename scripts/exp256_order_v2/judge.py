"""usage: judge.py vec_tag iters wm wl gamma   (7 recordings; mice1_4 is the referee)"""
import sys, time, numpy as np, torch
from state import StateSolver, KS; from real import load; from tok import G, C1; from nce import OUT, dev; from referee import Referee, to_characters
tag, iters, wm, wl, gm = sys.argv[1], int(sys.argv[2]), *map(float, sys.argv[3:6]); names = [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5) if (m, j) != (1, 4)]; t = time.time(); J = Referee(); print(f'known links {float(J.known.mean()):+.2f}, random {float(J.rand.mean()):+.2f}'); recs = []
for n in names: x = load(tag, n); x['z'] = torch.as_tensor(np.load(OUT / f'tw{tag}_{n}.npz')['z'][x['order']][:, :KS]).to(dev); recs.append(x)
S = StateSolver(recs, [(G, 4), (C1, 20)], extra=2748, ref=names.index('mice1_3'), gamma=gm, wm=wm, wl=wl)
for it in range(1, iters + 1):
    S.step(damp=.4)
    if it in (1, 2, 4, 7, 10, 14, 18, 24): S.report(t, it); print('    ', J(to_characters(S)), flush=True)
