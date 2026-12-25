"""EXP256: how much does each signal say about true neighbours? Measured on real boundaries found by the solver.
A pair (trial i, next trial j) of a recording is used only if the OTHER recordings make the link certain (>.9) and the passes of i and j are certain
without the evidence between i and j. Nats = log-probability of the true j among all training + Task 3 trials (and of i given j), chance 0.
usage: bcal.py joint_save prior hide -> pairs_{save}.npz and a table of weights for early (0-50 ms), late (50-100 ms) and slow state"""
import sys, numpy as np, torch
from nce import OUT, dev; from passchain import load, G, P; from joint import Joint, prepare, N4
save, prior, hide = sys.argv[1], sys.argv[2], sys.argv[3]; tag, ew = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 4 else ('f5', '1'); torch.manual_seed(0); names = [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5)]
S = Joint([prepare(tag, n, dict(prior=prior, hide=hide, ew=ew)) for n in names], warm=np.load(OUT / f'joint_{save}.npz')); lam = torch.zeros(P, G, G, device=dev)
for x in S.R:
    Ep = S.poolrows(x)
    for c in S.ch: lam[:, c] += S.evidence(x, c, S.left(x, c, S.rows(x, c), Ep))
S.lam = S.balance(lam); out = {}
for x in S.R:
    Ep = S.poolrows(x); I, J = [], []; A, B, C_ = [], [], []; Qf = S.links(); post = x['post'].clone(); post[:, 3] *= 1 - x['neutral'][:, None]
    for c in S.ch:
        own = S.evidence(x, c, S.left(x, c, S.rows(x, c), Ep)); Q = (S.lam[:, c] - own + S.lu[:, c][:, :, None] + S.lv[:, None] - np.log(G)).exp(); Q = Q / (Q.sum(2, keepdim=True) + S.slack); q, h = Q.max(2)
        f, k = x['F'][c].max(1); b, l = x['B'].max(1)  # [row, pass], [G, pass]
        for p in range(P):
            ok = (q[p] > .9) & (f[:, p] > .9) & (b[h[p], p] > .9); r = torch.where(ok)[0]; I.append(4 * (c.start + r) + k[r, p]); J.append(4 * h[p][r] + l[h[p][r], p])
    
    q, h = Qf.max(2); f, k = post.max(1)
    for p in range(P): w = q[p] * f[:, p] * f[h[p], p]; r = torch.where(w > .4)[0]; A.append(4 * r + k[r, p]); B.append(4 * h[p][r] + k[h[p][r], p]); C_.append(w[r])
    out[x['name'] + '_train'] = torch.stack([torch.cat(A), torch.cat(B)]).cpu().numpy(); out[x['name'] + '_w'] = torch.cat(C_).cpu().numpy(); print('training pairs', len(torch.cat(A)), 'expected right', round(float(torch.cat(C_).sum())))
    I, J = torch.cat(I), torch.cat(J); out[x['name']] = torch.stack([I, J]).cpu().numpy(); M = x['a'][I] @ x['b'].T + x['u'][I][:, None] + x['v']; print(x['name'], 'certain pairs', len(I), '| nats of the current score', round(float((M[torch.arange(len(I), device=dev), J] - torch.logsumexp(M, 1)).mean() + np.log(M.shape[1])), 2), flush=True)
np.savez(OUT / f'pairs_{save}.npz', **out)
