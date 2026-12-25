"""EXP259: do the recordings share the order of the Task 1 trials? Test at the level of single trials.

Look-alike characters raise the score of all 400 trial pairs of two groups; a real succession raises ONE of the 20 x 20. So the average of each block is removed first, and what is left can only be a
real succession (or noise). If two recordings show the same successions between the same characters, the order is shared.
Controls: training characters in the known shared order (must agree), random training characters (must not), and shuffled names.     usage: t1links.py mouse[,mouse]"""
import sys
import numpy as np
import torch
torch.set_num_threads(4)
D, X = '../../runs/exp259_overnight/', '../../runs/exp256_order_v2/'
top = np.load('../../runs/exp257_t1_clean/t1_fused.npz')['top']
J = np.load(X + 'joint_t1.npz')['j']
c = [5]
while len(c) < 340:
    c.append(int(J[0][c[-1]]))
known, rnd = np.array(c), np.random.default_rng(0).permutation(2748)[:340]


def sink(S, it=30):
    """one-to-one probabilities with a free place for everybody"""
    K = torch.exp((S - S.amax(1, keepdim=True)).clamp_min(-40))
    a = torch.ones(len(K)); b = torch.ones(K.shape[1])
    s0 = torch.exp(-S.amax(1))      # a trial without a partner scores exp(0) against everything
    for _ in range(it):
        a = 1 / (K @ b + s0 * 1.)
        b = 1 / (K.T @ a + 1e-3)
    return K * a[:, None] * b[None]


def tab(a, b, n, rep, clean=True):
    S = torch.as_tensor(a) @ torch.as_tensor(b).T
    S = S - S.mean(1, keepdim=True)
    S = S - S.mean(0, keepdim=True)
    g = torch.arange(n).repeat_interleave(rep)
    if clean:
        B = S.reshape(n, rep, n, rep).mean((1, 3))
        S = S - B[g][:, g]
    S[g[:, None] == g[None]] = -50
    l = torch.log_softmax(S, 1)
    r = torch.log_softmax(S, 0)
    q = torch.exp((l + r) / 2)       # both sides must agree
    K = q.reshape(n, rep, n, rep).sum((1, 3))
    return K.numpy(), float(l.amax(1).exp().mean()), l


T = {}
for m in sys.argv[1].split(','):
    for j in range(1, 5):
        z = np.load(D + f't1vec_{m}_{j}.npz')
        k = (0 if m == 'mice1' else 4) + j - 1
        o = (np.argsort(top[k])[:, None] * 20 + np.arange(20)).ravel()
        for cl in (True, False):
            K, s, _ = tab(z['a_t1'][o], z['b_t1'][o], 340, 20, cl)
            T.setdefault(('Task 1', cl), []).append(K)
            if cl:
                other = np.random.default_rng(1).permutation(len(z['b_tr']))[:6800]
                S = torch.as_tensor(z['a_t1'][o]) @ torch.as_tensor(z['b_tr'][other]).T
                S = S - S.mean(1, keepdim=True)
                S = S - S.mean(0, keepdim=True)
                S0 = torch.as_tensor(z['a_t1'][o]) @ torch.as_tensor(z['b_t1'][o]).T
                S0 = S0 - S0.mean(1, keepdim=True)
                S0 = S0 - S0.mean(0, keepdim=True)
                mx = lambda s_: float(torch.log_softmax(s_, 1).amax(1).exp().mean())
                print(m, j, f'best next trial takes: among Task 1 trials {mx(S0):.3f}, among training trials (cannot follow) {mx(S):.3f}, after removing block means {s:.3f}', flush=True)
            for n, q in (('known order', known), ('random characters', rnd)):
                i = (q[:, None] * 4 + np.arange(4)).ravel()
                T.setdefault((n, cl), []).append(tab(z['a_tr'][i], z['b_tr'][i], 340, 4, cl)[0])
off = ~np.eye(340, dtype=bool)
for (n, cl), K in T.items():
    print(n, '| block means removed' if cl else '| raw', '| correlation of the succession tables between recordings')
    print(np.round(np.corrcoef([k[off] for k in K]), 3))
