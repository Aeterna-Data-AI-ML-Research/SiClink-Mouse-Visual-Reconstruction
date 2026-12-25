"""EXP256: solver vectors, third generation: fast score as before plus slow activity directions learned along the recovered order.
Trials that count as unknown (Task 3 and, in a rehearsal, the hidden repeats) are treated alike: nothing is subtracted with their label.
usage: vec6.py joint_save out_tag hide_fraction [directions]"""
import sys, numpy as np, torch
from nce import OUT, dev; from slow import counts; from evoked import remove, mouse_tokens; from nce5 import load5, vectors; from vec5 import compress; from passchain import G, P
save, out, frac = sys.argv[1], sys.argv[2], float(sys.argv[3]); K = int(sys.argv[4]) if len(sys.argv) > 4 else 10; J = np.load(OUT / f'joint_{save}.npz'); nx = np.where(J['p'] > .7, J['j'], -1); half = np.random.default_rng(3).random(G) < .5
for m in ('mice1', 'mice2'):
    R, T = mouse_tokens(m); T = [t.copy() for t in T]; TR = []; HID = []
    for j, r in enumerate(R, 1):
        kind, lab = np.asarray(r.kind), np.asarray(r.label); i = np.where(kind == 0)[0]; tr = i[np.argsort(lab[i], kind='stable')]; TR.append(tr); h = np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(frac * G)]; HID.append(h); T[j - 1][tr[4 * h + 3]] = -1
    ne, nl = load5('A', m, R[0].U), load5('L', m, R[0].U); lv = [vectors(nl, r) for r in R]; lb = remove([x[1] for x in lv], T, '')
    res = remove([torch.cat([counts(r, 0, 125), counts(r, 125, 250)], 1) for r in R], T, f'{m} activity')
    for j, r in enumerate(R, 1):
        a, b = vectors(ne, r); a, b, keep = compress(torch.cat([a, .5 * lv[j - 1][0]], 1), torch.cat([b, lb[j - 1] * lv[j - 1][1].std(0)], 1)); X = res[j - 1].cpu().double(); X = (X - X.mean(0)) / X.std(0); post = J['post'][list(J['names']).index(f'{m}_{j}')].copy(); post[HID[j - 1], 3] = 0
        k, f = post.argmax(1), post.max(1); at = np.where(f > .7, TR[j - 1][4 * np.arange(G)[:, None] + k], -1).T; C = X.T @ X / len(X); e, v = torch.linalg.eigh(C + .15 * torch.eye(len(C), dtype=torch.double)); W = v @ torch.diag(e**-.5) @ v.T; Y = X @ W; pairs = []; cur = np.tile(np.arange(G), (P, 1))
        for lag in range(1, 11):
            cur = np.where(cur >= 0, np.take_along_axis(nx, np.maximum(cur, 0), 1), -1); q = np.where(cur >= 0, np.take_along_axis(at, np.maximum(cur, 0), 1), -1); ok = (at >= 0) & (q >= 0); pairs.append((at[ok], q[ok], np.tile(half, (P, 1))[ok]))
        def eig(sel):
            M = 0
            for (A, B, h), w in zip(pairs[:4], (1, 1, .7, .7)): s = sel(h); M = M + w * Y[A[s]].T @ Y[B[s]] / s.sum()
            ev, vec = torch.linalg.eigh((M + M.T) / 2); return vec[:, -K:].flip(1)
        ac = np.zeros((10, K))
        for side in (True, False):
            z = Y @ eig(lambda h: h == side); z = (z - z.mean(0)) / z.std(0)
            for l, (A, B, h) in enumerate(pairs): s = h != side; ac[l] += (z[A[s]] * z[B[s]]).mean(0).numpy() / 2
        z = Y @ eig(lambda h: h == h); z = (z - z.mean(0)) / z.std(0); S, Gm = np.zeros(K), np.zeros(K); grid = np.linspace(.5, .99, 50); wt = np.array([len(p[0]) for p in pairs], float)
        for d in range(K):
            best = None
            for g in grid:
                c = g**np.arange(1, 11); s = np.clip((wt * c * ac[:, d]).sum() / (wt * c * c).sum(), .02, .95); err = (wt * (ac[:, d] - s * c)**2).sum(); best = min(best, (err, s, g)) if best else (err, s, g)
            S[d], Gm[d] = best[1:]
        np.savez(OUT / f'tw{out}_{m}_{j}.npz', a=a.numpy(), b=b.numpy(), z=z.float().numpy(), s=S, g=Gm, label=r.label, kind=r.kind); print(m, j, f'kept {keep:.4f} | lag 1, unseen characters {np.round(ac[0], 2)} | share {np.round(S, 2)} | persistence {np.round(Gm, 2)}', flush=True)
