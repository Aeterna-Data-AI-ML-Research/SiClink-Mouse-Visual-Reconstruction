import sys, time, numpy as np, torch
import combine; from slots import Solver; from real import load; from tok import G, C1; from nce import OUT, Rec, dev; from slow import state_pair
combine.W = dict(mice1=(.5, 0.), mice2=(.7, 0.)); names = [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5)]; t = time.time()
for n in names: combine.build('v3', 'c0', *n.split('_'))
S = Solver([load('c0', r) for r in names], [(G, 4), (C1, 20)], extra=2748, ref=2)
for it in range(8): S.step(damp=.6)
p, j = S.links(); back = j[j] == torch.arange(len(j), device=dev); f = lambda q: int((p > q).sum())
print(f'{time.time()-t:.0f}s links p>.5 {f(.5)} p>.7 {f(.7)} p>.9 {f(.9)} | sum of best {float(p.sum()):.0f} | loops of two among p>.5: {int((back & (p>.5)).sum())}', flush=True)
np.savez(OUT / 'links_c0_all.npz', p=p.cpu().numpy(), j=j.cpu().numpy(), m4=np.stack([(x['match'][0] if i != 2 else torch.eye(4, device=dev).expand(G, 4, 4)).cpu().numpy() for i, x in enumerate(S.R)]))
# state along links, each recording: expected product over the uncertain matching of trials to positions (training characters)
P = []
for c in S.chunks:
    if c[0] == 0: x = (S.lam[S.rows(c)] + S.lu[S.rows(c)][:, None] + S.lv - np.log(S.L)).exp()[:, :4 * G]; P.append(torch.where(x > .02, x, 0))
P = torch.cat(P); n1 = float(P.sum()); P2 = P @ P; n2 = float(P2.sum()); P3 = P2 @ P; n3 = float(P3.sum()); P4 = P3 @ P; n4 = float(P4.sum()); print('expected right pairs at lag 1-4', round(n1), round(n2), round(n3), round(n4)); sh = torch.randperm(4 * G, device=dev)
for r, x in enumerate(S.R):
    m, s = names[r].split('_'); q = Rec(m, int(s)); _, z, c = state_pair(q, (0, 250), (0, 250)); z = z[torch.as_tensor(x['order'][:4 * G], device=dev)][:, :8]; z = (z - z.mean(0)) / z.std(0); z = z.clamp(-2.5, 2.5); z = z / z.std(0)
    M = x['match'][0] if r != 2 else torch.eye(4, device=dev).expand(G, 4, 4); zs = torch.bmm(M, z.reshape(G, 4, -1)).reshape(4 * G, -1); w = float((M**2).sum() / (4 * G))
    g = lambda Q, n: ((zs * (Q @ zs)).sum(0) / n).cpu().numpy(); print(names[r], f'matching certainty {w:.2f} | r at lag 1', g(P, n1).round(2), '| lag 2', g(P2, n2).round(2), '| lag 3', g(P3, n3).round(2), '| lag 4', g(P4, n4).round(2), '| chance', g(P[sh], n1).round(2)[:3], flush=True)
