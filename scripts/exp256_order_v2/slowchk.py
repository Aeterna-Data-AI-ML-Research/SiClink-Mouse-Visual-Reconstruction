import numpy as np, torch
from nce import OUT, dev; from slots import EPS; from seq import Seq, load_rec, G, C1
names = [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5)]; ref = 'mice2_4'; z = np.load(OUT / f'slowdir_{ref}.npz')
S = Seq([load_rec('f5', n, 'judge') for n in names], [(G, 4), (C1, 20)], extra=2748, ref=names.index(ref), wm=0, wl=0)
for _ in range(5): S.step(.4)
x, F, B = S.R[S.ref], S.F[S.ref], S.B[S.ref]; d = torch.as_tensor(z['d'][3], device=dev)[torch.as_tensor(x['order'], device=dev)]; nT = 4 * G; T = slice(0, nT); O = slice(nT, S.N); print('mean of the variable: training %.2f, Task 1 %.2f' % (float(d[T].mean()), float(d[O].mean())))
acc = torch.zeros(2, 2, 6, device=dev); bins = [0, .02, .1, .3, .6, 1.01]
for c in S.chunks:
    i = S.rows(c); P = S.probs(i, torch.log(S.right(S.left(F, c, S.like(x, c)), B) + EPS)); a = int(c[0]); 
    for b, sl in enumerate((T, O)):
        p = P[:, sl]
        for k in range(5): q = torch.where((p >= bins[k]) & (p < bins[k + 1]), p, 0); acc[a, b, k] += (d[i] * (q @ d[sl])).sum()
        acc[a, b, 5] += p.sum()
Q = torch.zeros(2, 2, 5, device=dev)
for c in S.chunks:
    i = S.rows(c); P = S.probs(i, torch.log(S.right(S.left(F, c, S.like(x, c)), B) + EPS)); a = int(c[0])
    for b, sl in enumerate((T, O)):
        p = P[:, sl]
        for k in range(5): Q[a, b, k] += p[(p >= bins[k]) & (p < bins[k + 1])].sum()
for a in (0, 1):
    for b in (0, 1): print(('training', 'Task 1')[a], '->', ('training', 'Task 1')[b], 'mass by link probability', bins, Q[a, b].cpu().numpy().round(0), 'correlation', (acc[a, b, :5] / Q[a, b]).cpu().numpy().round(3), flush=True)
