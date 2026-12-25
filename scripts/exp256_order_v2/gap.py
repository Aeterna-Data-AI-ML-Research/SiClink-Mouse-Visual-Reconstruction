"""EXP256: real boundaries versus cuts inside a trial. usage: gap.py pairs_save mouse
(1) same-unit spike pairs across the boundary: ratio true pairs / shuffled pairs by lag. Bursts and refractory periods must sit at the same lags as
    inside a trial (cut at 200 ms) if trials follow each other without a gap.
(2) distribution of the score at true boundaries, early and late parts separately."""
import sys, numpy as np, torch
from nce import Rec, OUT, dev; from passchain import G
z = np.load(OUT / f'pairs_{sys.argv[1]}.npz'); m = sys.argv[2]; edges = np.array([0, 2, 4, 6, 8, 10, 14, 18, 24, 32, 45, 60]); H = np.zeros((4, 11)); g = np.random.default_rng(0)
def lags(ta, ua, tb, ub, cut_a, cut_b):  # spikes in the 40 ms before cut_a and after cut_b; same unit; lag = time between them if there is no gap
    d = (cut_a - ta)[:, :, None] + (tb - cut_b)[:, None]; ok = (ua[:, :, None] == ub[:, None]) & (ta < cut_a)[:, :, None] & (ta >= cut_a - 40)[:, :, None] & (tb >= cut_b)[:, None] & (tb < cut_b + 40)[:, None]; return np.histogram(d[ok].cpu().numpy(), edges)[0]
T = []
for j in range(1, 5):
    r = Rec(m, j); I, J = z[f'{m}_{j}']; lab, kind = np.asarray(r.label), np.asarray(r.kind); i = np.where(kind == 0)[0]; tr = i[np.argsort(lab[i], kind='stable')]; t3 = np.where(kind == 2)[0]; h = np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)]; full = np.r_[tr, t3, tr.reshape(G, 4)[np.sort(h), 3]]; a, b = full[I], full[J]; t, u = torch.nan_to_num(r.t, nan=-1e6), r.u
    print(m, j, 'last spike times (ms), highest', np.round(float(t.max()), 2), 'first', np.round(float(t[t > -1e5].min()), 3)) if j == 1 else None
    for q in np.array_split(np.arange(len(a)), max(1, len(a) // 200)):
        H[0] += lags(t[a[q]], u[a[q]], t[b[q]], u[b[q]], 250., 0.)
        for _ in range(4): s = g.permutation(b)[:len(q)]; H[1] += lags(t[a[q]], u[a[q]], t[s], u[s], 250., 0.) / 4; H[3] += lags(t[a[q]], u[a[q]], t[s], u[s], 200., 200.) / 4
        H[2] += lags(t[a[q]], u[a[q]], t[a[q]], u[a[q]], 200., 200.)
    T.append((a, b))
print('lag (ms)            ', [f'{x}-{y}' for x, y in zip(edges[:-1], edges[1:])]); print('real boundary ratio ', np.round(H[0] / H[1], 2)); print('inside a trial ratio', np.round(H[2] / H[3], 2)); print('spike pairs', H[0].astype(int))
for j in range(1, 5):
    a, b = (torch.as_tensor(q, device=dev) for q in T[j - 1]); w = np.load(OUT / f'twel_{m}_{j}.npz'); f = lambda k: torch.as_tensor(w[k]).to(dev); k = torch.arange(len(a), device=dev); pool = torch.as_tensor(np.where(w['kind'] != 1)[0], device=dev); cols = torch.cat([b, pool[torch.randperm(len(pool), device=dev)[:4000]]]); E, L = f('ae')[a] @ f('be')[cols].T, f('al')[a] @ f('bl')[cols].T
    def nat(M):
        v = torch.zeros(len(cols), device=dev)
        for _ in range(6): uu = -torch.logsumexp(M + v, 1); v = -torch.logsumexp(M + uu[:, None], 0) + np.log(len(a) / len(cols))
        q = (M + uu[:, None] + v)[k, k] + np.log(len(cols)); return q
    print(f'{m}_{j}', ' | '.join(f'{n}: mean {float(q.mean()):.2f}, deciles {np.round(np.percentile(q.cpu().numpy(), [5, 20, 50, 80, 95]), 1)}' for n, q in (('early', nat(E)), ('late', nat(L)), ('early*.5', nat(.5 * E)), ('early+.5 late', nat(E + .5 * L)), ('half of that', nat(.5 * E + .25 * L)))), flush=True)
