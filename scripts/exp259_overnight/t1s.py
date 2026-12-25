"""EXP259: "trial j follows trial i" for all Task 1 trials of a recording: average score of the 16 neighbour networks r2 (EXP256). They were trained on training characters only, so every one of
them is honest here. CPU, one network in memory at a time. Trials are ordered by their Task 1 group.
writes /tmp/siclink259/S_{mouse}_{session}.npy [6800, 6800] half     usage (from scripts/exp256_order_v2): t1s.py mouse session [session ...]"""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch
import nce
nce.dev = 'cpu'
import nce5, slow, passchain
for q in (nce5, slow, passchain):
    if hasattr(q, 'dev'):
        q.dev = 'cpu'
import bnet
bnet.dev = 'cpu'
from bnet import BNet, TW, fa, fb, z_, counts, load5, Rec, OUT
torch.set_num_threads(4)
m = sys.argv[1]
for j in map(int, sys.argv[2:]):
    r = Rec(m, j)
    kind, lab = np.asarray(r.kind), np.asarray(r.label)
    i = np.where(kind == 1)[0]
    i = i[np.argsort(lab[i], kind='stable')]
    A, L = load5('A', m, r.U), load5('L', m, r.U)
    with torch.no_grad():
        q = torch.arange(r.n).split(2290)
        n = lambda x: (x - x.mean(0)) / x.std(0).clamp_min(.05)
        w = torch.stack([n(counts(r, *t)) for t in TW], 2)[i]
        f = dict(fa=z_(torch.cat([fa(r, k, 250.) for k in q]))[i], fbA=z_(torch.cat([fb(r, k, 0., A.win) for k in q]))[i], fbL=z_(torch.cat([fb(r, k, float(L.start), L.win) for k in q]))[i])
        u = lambda x: x.reshape(len(x), r.U, -1)
        f['xa'] = torch.cat([w, u(f['fa'])], 2).flatten(1)
        f['xb'] = torch.cat([w, u(f['fbA'])], 2).flatten(1)
        f = {k: v.float() for k, v in f.items()}
        S = torch.zeros(len(i), len(i))
        fs = [OUT / f'bnet_r2f{k}s{s}_{m}.pt' for k in range(8) for s in (0, 1)]
        for q in fs:
            z = torch.load(q, map_location='cpu', weights_only=False)
            U_, na, nb, d, h, p, k = z['cfg']
            net = BNet(m, U_, na, nb, d, h, p, k)
            net.load_state_dict(z['net'])
            net.eval()
            S.addmm_(net.a(f), net.b(f).T, alpha=1 / len(fs))
            del net, z
    np.save(f'/tmp/siclink259/S_{m}_{j}.npy', S.half().numpy())
    np.save(f'/tmp/siclink259/trial_{m}_{j}.npy', i)
    print(m, j, 'scores', tuple(S.shape), f'spread {float(S.std()):.2f}', flush=True)
