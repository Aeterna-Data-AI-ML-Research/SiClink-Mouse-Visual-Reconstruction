"""EXP257: shared order in Task 1, tested with the trained neighbour networks (EXP256, never trained on Task 1 trials). CPU only.
For each recording: score "trial j follows trial i" for all 6,800 x 6,800 trials, then the evidence that character h follows character g in at least one of the 20 repeats.
Shared order -> these tables correlate between recordings. Control: the same computation on training trials of 340 characters that are neighbours in the known order."""
import sys, numpy as np, torch
sys.path.insert(0, '.')
import nce; nce.dev = 'cpu'
import nce5, slow, passchain
for q in (nce5, slow, passchain):
    if hasattr(q, 'dev'): q.dev = 'cpu'
import bnet; bnet.dev = 'cpu'
from bnet import *
torch.set_num_threads(3)
R1 = OUT.parent / 'exp257_t1_clean'; top = np.load(R1 / 't1_clean.npz')['top']
def vec(m, j, tag, kind_):
    r = Rec(m, j); kind = np.asarray(r.kind); lab = np.asarray(r.label); A, L = load5('A', m, r.U), load5('L', m, r.U); i = np.where(kind == kind_)[0]; i = i[np.argsort(lab[i], kind='stable')]
    with torch.no_grad():
        q = torch.arange(r.n).split(2290); n = lambda x: (x - x.mean(0)) / x.std(0).clamp_min(.05); w = torch.stack([n(counts(r, *t)) for t in TW], 2)
        f = dict(fa=z_(torch.cat([fa(r, k, 250.) for k in q])), fbA=z_(torch.cat([fb(r, k, 0., A.win) for k in q])), fbL=z_(torch.cat([fb(r, k, float(L.start), L.win) for k in q])))
        u = lambda x: x.reshape(len(x), r.U, -1); f['xa'] = torch.cat([w, u(f['fa'])], 2).flatten(1); f['xb'] = torch.cat([w, u(f['fbA'])], 2).flatten(1); f = {k: v[i].float() for k, v in f.items()}; a = b = None; aa, bb = [], []
        for s in (0, 1):
            z = torch.load(OUT / f'bnet_{tag}f0s{s}_{m}.pt', map_location='cpu', weights_only=False); U_, na, nb, d, h, p, k = z['cfg']; net = BNet(m, U_, na, nb, d, h, p, k); net.load_state_dict(z['net']); net.eval(); aa.append(net.a(f)); bb.append(net.b(f))
    return torch.cat(aa, 1) / 2, torch.cat(bb, 1), lab[i]
def table(a, b, n, rep):
    S = a @ b.T; S -= S.mean(1, keepdim=True); S -= S.mean(0, keepdim=True); g = torch.arange(n).repeat_interleave(rep); S[g[:, None] == g[None]] = -50
    l = torch.log_softmax(S, 1) + torch.log_softmax(S, 0); K = torch.logsumexp(l.reshape(n, rep, n, rep).permute(0, 2, 1, 3).reshape(n, n, -1), 2); K.fill_diagonal_(float('nan')); K = K - K.nanmean(1, keepdim=True); K = K - K.nanmean(0, keepdim=True)
    return torch.nan_to_num(K).numpy(), float(torch.softmax(S, 1).amax(1).mean())
J = np.load(OUT / 'joint_t1.npz')['j'][0]; c = [5]
while len(c) < 340: c.append(int(J[c[-1]]))
c = np.array(c); Ks, Kc = [], []
for k, (m, j) in enumerate([(m, j) for m in ('mice1', 'mice2') for j in range(1, 5)]):
    tag = dict(mice1='h2', mice2='r1')[m]; a, b, _ = vec(m, j, tag, 1); o = (np.argsort(top[k])[:, None] * 20 + np.arange(20)).ravel(); K, s = table(a[o], b[o], 340, 20); Ks.append(K)
    a, b, _ = vec(m, j, tag, 0); o = (c[:, None] * 4 + np.arange(4)).ravel(); K2, s2 = table(a[o], b[o], 340, 4); Kc.append(K2); print(m, j, 'best next trial takes', round(s, 3), 'of the probability in Task 1,', round(s2, 3), 'in the control', flush=True)
for n, x in (('Task 1', Ks), ('control: training characters in known order', Kc)): print(n); print(np.round(np.corrcoef([q.ravel() for q in x]), 3))
np.savez(R1 / 't1order2.npz', Ks=np.stack(Ks))
