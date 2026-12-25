"""EXP259: can one sequence of characters be followed through the Task 1 trials of all eight recordings at once?

State of a chain: its current character and, for every recording, a belief over which of the character's 20 trials it is at. A step to character h has the evidence
sum over recordings of log sum_ab belief(a) LR(a, b) / 20. A shared order keeps the beliefs locked, so the evidence per step stays high. Control: names scrambled per recording.
usage: t1chain.py test [steps=15] [keep=4] [t=1.0]"""
import sys
import time
import numpy as np
import torch
torch.set_num_threads(4)
T, D = '/tmp/siclink259/', '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/'
REC = [(m, j) for m in ('mice1', 'mice2') for j in range(1, 5)]


def balance(S, it=6):
    """row and column averages of exp(S) become 1: S is then a log likelihood ratio against a random trial"""
    n = S.shape[0]
    u, v = torch.zeros(n), torch.zeros(n)
    for _ in range(it):
        u = torch.cat([-(torch.logsumexp(S[k] + v, 1) - np.log(n)) for k in torch.arange(n).split(1700)])
        v = -(torch.logsumexp(S + u[:, None], 0) - np.log(n))
    return u, v


def load(t=1., names=None):
    """per recording the log likelihood ratios with rows and columns ordered by character, and how certain each character's group is"""
    f = np.load(D + 'exp257_t1_clean/t1_fused.npz')
    top, post = f['top'], f['post']
    L, C = [], []
    for r, (m, j) in enumerate(REC):
        g = np.argsort(top[r]) if names is None else np.argsort(names[r])
        o = (g[:, None] * 20 + np.arange(20)).ravel()
        S = torch.from_numpy(np.load(T + f'S_{m}_{j}.npy')[o][:, o].astype('f4')) * t
        q = torch.arange(340).repeat_interleave(20)
        S[q[:, None] == q[None]] = -30.
        u, v = balance(S)
        S += u[:, None]
        S += v
        L.append(S.clamp_(-12, 12).half())
        C.append(torch.from_numpy(post[r][g, np.arange(340)].astype('f4')))
    return L, torch.stack(C)


def extend(L, C, cur, al):
    """cur [B], al [B, 8, 20] -> evidence [B, 340, 8] and new beliefs [B, 340, 8, 20]"""
    B = len(cur)
    ev, nb = torch.zeros(B, 340, 8), torch.zeros(B, 340, 8, 20)
    for r in range(8):
        rows = (cur[:, None] * 20 + torch.arange(20)).reshape(-1)
        x = L[r][rows].float().exp_().view(B, 20, 6800)
        y = torch.einsum('ba,bab->bb', al[:, r], x) if False else torch.bmm(al[:, r][:, None], x)[:, 0].view(B, 340, 20)
        s = y.mean(2)
        c = C[r] * C[r][cur][:, None]                     # both groups must carry the right name for the evidence to count
        ev[:, :, r] = torch.log(c * s + 1 - c + 1e-3)
        nb[:, :, r] = (y + .02) / (y + .02).sum(2, keepdim=True)
    return ev, nb


def run(L, C, steps, keep):
    B = 340
    cur, al = torch.arange(340), torch.full((340, 8, 20), 1 / 20)
    start = torch.arange(340)
    tot = torch.zeros(B)
    path = cur[:, None]
    hist = []
    for s in range(steps):
        E, N = [], []
        for k in torch.arange(len(cur)).split(170):
            e, n = extend(L, C, cur[k], al[k])
            e = e.sum(2)
            e[torch.arange(len(k))[:, None], path[k]] = -99      # no character twice in a short stretch
            v, i = e.topk(keep, 1)
            E.append((v, i))
            N.append(n[torch.arange(len(k))[:, None], i])
        v, i = torch.cat([a for a, _ in E]), torch.cat([b for _, b in E])
        n = torch.cat(N).reshape(-1, 8, 20)
        t2 = (tot[:, None] + v).reshape(-1)
        st = start.repeat_interleave(keep)
        p2 = torch.cat([path.repeat_interleave(keep, 0), i.reshape(-1, 1)], 1)
        # the best chains of every start
        o = torch.argsort(st.double() * 1e6 - t2.double())
        st_ = st[o]
        rank = torch.arange(len(o)) - torch.searchsorted(st_, st_)
        o = o[rank < keep]
        cur, al, start, path = p2[o, -1], n[o], st[o], p2[o]
        gain = t2[o] - tot.repeat_interleave(keep)[o]
        tot = t2[o]
        best = torch.stack([tot[start == c].max() for c in range(340)])
        lock = al.amax(2).mean(0)
        hist.append((float(best.mean()), float(best.max()), lock.numpy().round(2)))
        print(f'  step {s+1:2d}: evidence so far, average over starts {hist[-1][0]:6.1f}, best {hist[-1][1]:6.1f}; belief in one trial, by recording {hist[-1][2].tolist()}', flush=True)
    return path, tot, start


if __name__ == '__main__':
    opt = dict(q.split('=') for q in sys.argv[2:])
    t0 = time.time()
    steps, keep, t = int(opt.get('steps', 15)), int(opt.get('keep', 4)), float(opt.get('t', 1.))
    for control in (0, 1):
        names = None
        if control:
            top = np.load(D + 'exp257_t1_clean/t1_fused.npz')['top']
            names = np.stack([np.random.default_rng(r).permutation(340)[q] for r, q in enumerate(top)])
        L, C = load(t, names)
        if control:
            C = torch.stack([c[torch.randperm(340)] for c in C])
        print('CONTROL, scrambled names' if control else 'Task 1', f'| {time.time()-t0:.0f}s', flush=True)
        path, tot, start = run(L, C, steps, keep)
        if not control:
            np.savez(T + 'chain_test.npz', path=path.numpy(), tot=tot.numpy(), start=start.numpy())
        del L
    print(f'{time.time()-t0:.0f}s')
