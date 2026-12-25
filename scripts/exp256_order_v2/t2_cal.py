"""EXP256: how good and how certain are the Task 2 starts, judged by the solved mouse 1 session (order solution as truth)"""
import numpy as np, torch
from nce import Rec, OUT, dev; from groups import win, sink; from tmpl import scores; from passchain import G
ar = torch.arange(G, device=dev)
for m in ('mice1', 'mice2'):
    r = Rec(m, 5); q = torch.as_tensor(np.asarray(r.label), device=dev); z = np.load(OUT / f't2_start_{m}.npz'); ids = np.load(OUT / f'ev_{m}_5.npz')['ids']; assert (z['ids'] == ids).all()
    A = torch.as_tensor(z['logits'], device=dev); B = scores(win(r), q, m, [1, 2, 3, 4], 1., .1, dims=100); A = (A - A.mean(1, True)) / A.std(); B = (B - B.mean(1, True)) / B.std()
    t = torch.as_tensor(np.load(OUT / f'groups_{m}_5.npz')['R'].astype('f4').argmax(1), device=dev)
    for wa, wb in ((0, 1), (1, 0), (1, .5), (1, 1), (.5, 1)):
        o = []
        for te in (.7, 1., 1.5, 2., 3.):
            R = sink((wa * A + wb * B) * te); o.append(f'{te}: claims {float(R.amax(1).mean()):.3f}' + (f' right {float((R.argmax(1) == t).float().mean()):.3f} bits {float(torch.log2(R[ar, t].clamp_min(1e-9)).mean()) + np.log2(G):.2f}' if m == 'mice1' else ''))
        print(m, 'EXP192', wa, 'templates', wb, '|', ' | '.join(o), flush=True)
