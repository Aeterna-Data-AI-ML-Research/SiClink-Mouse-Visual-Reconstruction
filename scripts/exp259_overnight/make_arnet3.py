"""EXP259: writes scripts/exp256_order_v2/arnet3.py = arnet2.py + the Task 1 trials of the four labelled sessions as further training data (t1=1).

With the Task 1 sequence known (t1seq.py, t1place.py) each of its 27,200 trials per mouse has a known character, known neighbours and known slow activity. The 340 characters get numbers 2748..3087,
their places come after the 13,740 training places. Rates are standardised within the block. Everything about the judged Task 3 trials stays as it was."""
import re
P = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2/'
s = open(P + 'arnet2.py').read()


def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a)
    s = s.replace(a, b)


sub('"""EXP259: the spike-prediction network of arnet.py', '"""Written by exp259_overnight/make_arnet3.py: arnet2.py + t1=1 (Task 1 trials as training data).\n\nEXP259: the spike-prediction network of arnet.py')
sub("SHAPE = 128\n", "SHAPE = 128\nD59 = OUT.parent / 'exp259_overnight'\nNT, CH = 6800, 340\n")
# ---- recording
sub("def __init__(s, m, j, full, at, W, rev, extra=None, fill=None):", "def __init__(s, m, j, full, at, W, rev, extra=None, fill=None, t1=None):")
sub("        t, u, s.U, s.j = e['t'][full], e['u'][full], int(e['units']), j\n        n = len(t)\n",
    "        n1 = len(full)\n        if t1 is not None:  # Task 1 trials follow as further rows, their places as further places\n            full, at = np.r_[full, t1[0]], np.r_[at, np.where(t1[1] >= 0, t1[1] + n1, -1)]\n        t, u, s.U, s.j = e['t'][full], e['u'][full], int(e['units']), j\n        n = len(t)\n")
sub("        x = s.X.float().sqrt()\n        mu, sd = x.mean(0), x.std((0, 1)).clamp_min(.05)\n        s.Z = ((x - mu) / sd).clamp(-4, 6).half()\n        rate = s.X.float().mean(0)\n        s.base = torch.log(.97 * rate + .03 * rate.mean(0) + 1e-3)\n        tot = s.X.float().sum(1).sqrt()\n        tot = ((tot - tot.mean(0)) / tot.std(0).clamp_min(.05))\n",
    """        s.blk = (torch.arange(n, device=dev) >= n1).long()
        Zs, bs, ts = [], [], []
        for q in (slice(0, n1), slice(n1, n)):
            if q.start == q.stop:
                bs.append(bs[0])
                continue
            x = s.X[q].float()
            rate = x.mean(0)
            bs.append(torch.log(.97 * rate + .03 * rate.mean(0) + 1e-3))
            y = x.sum(1).sqrt()
            ts.append((y - y.mean(0)) / y.std(0).clamp_min(.05))
            x = x.sqrt_()
            Zs.append(((x - x.mean(0)) / x.std((0, 1)).clamp_min(.05)).clamp(-4, 6).half())
            del x
        s.Z, s.base, tot = torch.cat(Zs), torch.stack(bs), torch.cat(ts)
""")
sub("a, w = torch.zeros(NS, s.U, device=dev), torch.zeros(NS, device=dev)", "a, w = torch.zeros(len(ok), s.U, device=dev), torch.zeros(len(ok), device=dev)")
# ---- mouse
sub("        s.W = W = walks(nx, pv, 40)\n", """        s.W = W = walks(nx, pv, 40)
        s.ch, s.C, t1 = torch.arange(NS, device=dev) % G, G, {}
        if int(opt['t1']):
            zs = {j: np.load(D59 / f't1place2_{m}_{j}.npz') for j in range(1, 5)}
            seq, cut = zs[1]['seq'].astype(int), torch.as_tensor(np.r_[zs[1]['cut'], True], device=dev)
            # after the places of the sequence come 20 spare places per character, without neighbours, for trials whose place is not settled
            s.ch, s.C = torch.cat([s.ch, G + torch.as_tensor(seq, device=dev), G + torch.arange(NT, device=dev) // 20]), G + CH
            n, spare = torch.arange(len(seq), device=dev), torch.full((NT,), -1, device=dev)
            far = [[torch.where((n + q * d >= 0) & (n + q * d < len(seq)), NS + n + q * d, -1) for q in range(41)] for d in (-1, 1)]
            c1, c2 = cut[:-1], cut[1:]                       # break before a place, break after it
            before = torch.cat([c1[:1], c1[:-1]])
            far[0][1], far[0][2] = torch.where(c1, -1, far[0][1]), torch.where(c1 | before, -1, far[0][2])
            after = torch.cat([c2[1:], c2[-1:]])
            far[1][1], far[1][2] = torch.where(c2, -1, far[1][1]), torch.where(c2 | after, -1, far[1][2])
            far = [[torch.cat([a, spare if q else torch.arange(NT, device=dev) + NS + len(seq)]) for q, a in enumerate(b)] for b in far]
            s.W = W = tuple([torch.cat([W[d][q], far[d][q]]) for q in range(41)] for d in (0, 1))
            for j, z in zs.items():
                pl = np.full(len(seq) + NT, -1)
                ok = (z['p'] > .75) & (z['place'] >= 0)
                pl[z['place'][ok]] = np.flatnonzero(ok)
                k = np.flatnonzero(~ok)
                k = k[np.argsort(z['char'][k], kind='stable')]
                c = z['char'][k]
                pl[len(seq) + 20 * c + np.arange(len(k)) - np.searchsorted(c, c)] = k
                t1[j] = (z['trial'].astype(int), pl)
            s.V = torch.cat([V, torch.zeros(CH, V.shape[1], device=dev)])
        s.none = np.full(len(s.ch) - NS, -1)
""")
sub("s.X.append(Rec6(m, j, full, at.reshape(-1), W, rev))", "s.X.append(Rec6(m, j, full, np.r_[at.reshape(-1), s.none], W, rev))")
sub("places(m, 5, '', s5=s5).reshape(-1), W, rev))", "np.r_[places(m, 5, '', s5=s5).reshape(-1), s.none], W, rev))")
sub("s.X.append(Rec6(m, j, full, at, W, rev, placed(opt['prom'], opt['promote']), placed(opt['prom'] or opt['gaps'], opt['fill'])))",
    "s.X.append(Rec6(m, j, full, at, W, rev, placed(opt['prom'], opt['promote']), placed(opt['prom'] or opt['gaps'], opt['fill']), t1.get(j)))")
sub("s.TS, s.TN = torch.zeros(G, B, U, device=dev), torch.zeros(G, device=dev)", "s.TS, s.TN = torch.zeros(s.C, B, U, device=dev), torch.zeros(s.C, device=dev)")
sub("s.QS, s.QN = torch.zeros(G, B, U, device=dev), torch.zeros(G, device=dev)", "s.QS, s.QN = torch.zeros(s.C, B, U, device=dev), torch.zeros(s.C, device=dev)")
sub("s.TS.index_add_(0, k % G, x.Z[x.at[k]].float())", "for q in k.split(4096):\n                s.TS.index_add_(0, s.ch[q], x.Z[x.at[q]].float())")
sub("s.TN.index_add_(0, k % G, torch.ones(len(k), device=dev))", "s.TN.index_add_(0, s.ch[k], torch.ones(len(k), device=dev))")
sub("s.QS.index_add_(0, W[0][1][q] % G, x.Z[x.at[q]].float() - s.mean[q % G])", "s.QS.index_add_(0, s.ch[W[0][1][q]], x.Z[x.at[q]].float() - s.mean[s.ch[q]])")
sub("s.QN.index_add_(0, W[0][1][k] % G, torch.ones(len(k), device=dev))", "s.QN.index_add_(0, s.ch[W[0][1][k]], torch.ones(len(k), device=dev))")
sub("g, pc, has = pos % G, C1.clamp_min(0) % G, (C1 >= 0)", "g, pc, has = s.ch[pos], s.ch[C1.clamp_min(0)], (C1 >= 0)")
sub("return (x.X[rows].float() * o - x.base.exp() * (o.exp() - 1)).sum(2)", "return (x.X[rows].float() * o - x.base[x.blk[rows]].exp() * (o.exp() - 1)).sum(2)")
# ---- training
sub("query=0, qfile='', qthr=.8, top=40, load=0)", "query=0, qfile='', qthr=.8, top=40, load=0, t1=0)")
sub("        split.append([d[:, pm[:1500]], d[:, pm[1500:]]])\n",
    "        old = d[1, pm] < NS  # unseen trials are always of the usual kind, so the number can be compared with other networks\n        first = pm[old]\n        split.append([d[:, first[:1500]], d[:, torch.cat([first[1500:], pm[~old]])]])\n")
s = re.sub(r"arnet2_\{", "arnet3_{", s)
sub("taken = set((torch.where(x.at >= 0)[0] % G).tolist())", "taken = set(s_ for s_ in mo.ch[torch.where(x.at >= 0)[0]].tolist() if s_ < G)")
open(P + 'arnet3.py', 'w').write(s)
print('written; places of the judged gaps stay below', 13740, '| left over "% G":', [l.strip()[:90] for l in s.splitlines() if '% G' in l])
