"""EXP256: are the neighbour messages honest? Labelled session, everybody's place known; score each trial's true character among all characters at its pass. Fits weights."""
import sys, numpy as np, torch
from nce import Rec, OUT, dev; from nce5 import load5, vectors; from vec5 import compress; from groups import lse, std, G, P
J = np.load(OUT / 'joint_t1.npz'); names = [str(n) for n in J['names']]; qn = torch.as_tensor(J['p'].astype('f4'), device=dev).clamp(max=.995); nx = torch.as_tensor(J['j'], device=dev); pv, qp = torch.zeros_like(nx), torch.zeros_like(qn)
for p in range(P): o = qn[p].argsort(); pv[p, nx[p, o]], qp[p, nx[p, o]] = o, qn[p, o]
def balance(a, b, it=6):
    T = len(a); v = torch.zeros(T, device=dev)
    for _ in range(it):
        u, ac = [], torch.full((T,), -torch.inf, device=dev)
        for k in torch.arange(T, device=dev).split(2748): M = a[k] @ b.T + v; w = -lse(M, 1); u.append(w); ac = torch.logaddexp(ac, lse(M - v + w[:, None], 0))
        v = -ac
    return torch.cat(u) + np.log(T), v
if __name__ == '__main__':
    for m, j in [(q.split('_')[0], int(q.split('_')[1])) for q in sys.argv[1:]]:
        r = Rec(m, j); kind, lab = np.asarray(r.kind), np.asarray(r.label); i = np.where(kind == 0)[0]; i = i[np.argsort(lab[i], kind='stable')]; tr = torch.as_tensor(i, device=dev); T = len(i); ps = torch.as_tensor(J['post'][names.index(f'{m}_{j}')]).reshape(T, P).to(dev); sure = ps.amax(1) > .8; pa = ps.argmax(1); c = torch.arange(T, device=dev) // 4
        occ = torch.full((P, G), -1, dtype=torch.long, device=dev); k = torch.where(sure)[0]; occ[pa[k], c[k]] = k
        ae, be = vectors(load5('A', m, r.U), r); al, bl = vectors(load5('L', m, r.U), r)
        for lab_, lw in (('early only', 0.), ('early + .5 late', .5), ('early + 1 late', 1.)):
            a, b, _ = compress(torch.cat([ae, lw * al], 1), torch.cat([be, std(bl) * bl.std(0)], 1)); a, b = a.to(dev)[tr], b.to(dev)[tr]; u, v = balance(a, b); q = k[torch.as_tensor(np.random.default_rng(0).permutation(len(k))[:3000], device=dev)]; out = []
            for s in (.4, .6, .8, 1.):
                S = torch.zeros(2, len(q), G, device=dev)
                for p in range(P):
                    w = torch.where(pa[q] == p)[0]
                    for d, (nb, qq) in enumerate(((nx, qn), (pv, qp))):
                        o = occ[p, nb[p]]; E = (a[q[w]] @ b[o.clamp_min(0)].T + u[q[w]][:, None] + v[o.clamp_min(0)]) if d == 0 else (b[q[w]] @ a[o.clamp_min(0)].T + v[q[w]][:, None] + u[o.clamp_min(0)]); S[d, w] = torch.log(qq[p] * (E * s).clamp(-20, 14).exp() + 1 - qq[p] + 1e-4) * (o >= 0)
                ar = torch.arange(len(q), device=dev); out.append(f'{s}: ' + ' '.join(f'{float((torch.log_softmax(x, 1)[ar, c[q]]).mean()) + np.log(G):.2f}' for x in (S[0], S[1], S.sum(0))))
            print(m, j, lab_, 'nats next, previous, both | scale', ' | '.join(out), flush=True)
