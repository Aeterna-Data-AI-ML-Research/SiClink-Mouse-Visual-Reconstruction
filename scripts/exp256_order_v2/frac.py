"""What share of recovered links are exactly right? Compare the best-cell statistic of links with (a) random pairs and (b) known links made by cutting
trials at 210 ms, for the first score (never trained on boundaries), on session 4. Links come from sessions 1-3."""
import numpy as np, torch
from em import R4, G, OUT, dev; from nce import Rec, Net, feat, z_, CA, CB; from links import sink
pi = torch.as_tensor(np.load(OUT / 'pi_no4.npy')).to(dev); bins = [-9, 2, 3, 4, 5, 6, 7, 9, 99]
def inter(M): return (M - M.mean(1, keepdim=True) - M.mean(2, keepdim=True) + M.mean((1, 2), keepdim=True)).amax((1, 2)).cpu().numpy()
def cells(a, b, i, j): return torch.einsum('nad,nbd->nab', a.reshape(G, 4, -1)[i], b.reshape(G, 4, -1)[j])
H = lambda x: (np.histogram(x, bins)[0] / len(x)).round(3)
for m, U in (('mice1', 134), ('mice2', 78)):
    r = R4(f'{m}_4'); q = Rec(m, 4); net = Net(U).to(dev); net.load_state_dict(torch.load(OUT / f'nce_{m}.pt', map_location=dev)); net.eval(); o = np.flatnonzero(q.kind == 0); o = torch.as_tensor(o[np.argsort(q.label[o], kind='stable')], device=dev)
    with torch.no_grad(): ka = net.k.exp() * torch.cat([net.A(z_(feat(q, x, 210., 'A', CA, 150.)))[0] for x in o.split(2748)]); kb = torch.cat([net.B(z_(feat(q, x, 210., 'B', CB, 40.)))[0] for x in o.split(2748)])
    g = torch.arange(G, device=dev); p = torch.randperm(G, device=dev); fill = kb.reshape(G, 4, -1)[p].clone(); fill[:, 0] = kb.reshape(G, 4, -1)[:, 0]      # known: trial 0 continues, three fillers
    known = inter(cells(ka, fill.reshape(4 * G, -1), g, g)); print(m, 'bins', bins); print('   known links     ', H(known), f'mean {known.mean():.2f}')
    for lo, hi in ((.99, 2), (.9, .99), (.5, .9), (.2, .5), (.05, .2)):
        i, j = torch.where((pi >= lo) & (pi < hi)); x = inter(cells(r.a, r.b, i, j)); y = np.concatenate([inter(cells(r.a, r.b, i, torch.randperm(G, device=dev)[j])) for _ in range(5)])
        f = (x.mean() - y.mean()) / (known.mean() - y.mean()); print(f'   links p {lo:.2f}-{min(hi,1):.2f} {H(x)} mean {x.mean():.2f} random {y.mean():.2f} -> share right if boundaries behave like cuts: {100*f:.0f}% +- {100*x.std()/len(x)**.5/(known.mean()-y.mean()):.0f}  (n={len(x)})', flush=True)
    print('   random          ', H(y))
