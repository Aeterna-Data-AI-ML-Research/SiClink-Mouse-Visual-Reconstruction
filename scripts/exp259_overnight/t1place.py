"""EXP259: Task 1 with the recovered sequence. For one recording: which trial sits at which place, and which character is which group.

Forward and backward messages along the sequence (exact for a chain when repeated), a one-to-one match of the 20 trials of a group with the 20 places of a character, and one character per group.
hold=.3: the picture evidence of 30% of the groups is hidden; the order alone has to name them. Judged on hidden groups whose picture answer was settled (> .97).
usage: t1place.py mouse session [seq=t1seq] [hold=0] [it=10] [w=1 weight of the order in the name; 1 had the best log-prob in both strict tests] [save=1 out=t1place] [ctl=1 shuffled sequence]"""
import sys
import time
import numpy as np
import torch
from t1chain import balance, T, D
torch.set_num_threads(4)
m, j = sys.argv[1], int(sys.argv[2])
opt = dict(q.split('=') for q in sys.argv[3:])
IT, w, hold = int(opt.get('it', 10)), float(opt.get('w', 1)), float(opt.get('hold', 0))
t0 = time.time()
r = (0 if m == 'mice1' else 4) + j - 1
seq = np.load(D + f"exp259_overnight/{opt.get('seq', 't1seq')}.npz")['seq'].astype(int)
if 'ctl' in opt:
    seq = np.random.default_rng(1).permutation(seq)
N = len(seq)
cnt = np.bincount(seq, minlength=340)
cut = np.load(D + f"exp259_overnight/{opt.get('seq', 't1seq')}.npz")
cut = cut['cut'].astype(bool) if 'cut' in cut.files else np.zeros(N, bool)
cut[0] = True
place = np.full((340, 20), -1)                                  # places of every character, -1: missing in the sequence
for c in range(340):
    q = np.flatnonzero(seq == c)[:20]
    place[c, :len(q)] = q
f = np.load(D + 'exp257_t1_clean/t1_fused.npz')
pic = np.log(f['post'][r].astype('f8') + 1e-6)
top, sure = f['top'][r], f['post'][r].max(1) > .97
hid = np.random.default_rng(r).permutation(340)[:int(hold * 340)]
pic[hid] = 0.
pic = torch.from_numpy(pic.astype('f4'))

S = torch.from_numpy(np.load(T + f'S_{m}_{j}.npy').astype('f4'))
g = torch.arange(340).repeat_interleave(20)
S[g[:, None] == g[None]] = -30.
u, v = balance(S)
S += u[:, None]
S += v
E = S.clamp_(-9, 9).exp_()
E.div_(E.mean())
pl = torch.as_tensor(place).reshape(-1)                          # column order: character by character
ok = pl >= 0


def names(X, extra):
    """X [6800 trials, 340 * 20 places by character]: log evidence. -> name belief, local factors"""
    M = X.view(340, 20, 340, 20).permute(0, 2, 1, 3).reshape(-1, 20, 20)
    a, b = torch.zeros(len(M), 20, 1), torch.zeros(len(M), 1, 20)
    for _ in range(8):
        a = -torch.logsumexp(M + b, 2, keepdim=True)
        b = -torch.logsumexp(M + a, 1, keepdim=True)
    lp = M + a + b
    p = lp.exp()
    F = (p * (M - lp)).sum((1, 2)) + ((1 - p) * torch.log1p(-p.clamp(max=1 - 1e-6))).sum((1, 2))
    G_ = F.view(340, 340)
    G_ = G_ - G_.amax(1, keepdim=True)
    Q = w * G_ + extra
    for _ in range(40):
        Q = Q - torch.logsumexp(Q, 1, keepdim=True)
        Q = Q - torch.logsumexp(Q, 0, keepdim=True)
    Q = Q - torch.logsumexp(Q, 1, keepdim=True)
    ab = (a + b).view(340, 340, 20, 20).permute(0, 2, 1, 3).reshape(6800, 6800)
    lab = lp.view(340, 340, 20, 20).permute(0, 2, 1, 3).reshape(6800, 6800)
    qq = Q.repeat_interleave(20, 0).repeat_interleave(20, 1)
    if opt.get('loc', 'q') == 'q':                                # the match inside a group is not fed back: it made the beliefs swing between rounds
        ab = 0.
    return Q, ab + qq, lab + qq, G_


def report(it, Q):
    q = Q.exp()
    a = q.argmax(1).numpy()
    s = f'  {it}: certainty {float(q.amax(1).mean()):.3f}, same name as before {np.mean(a == top):.3f}, where the pictures were sure {np.mean((a == top)[sure]):.3f}'
    if hold:
        h = hid[sure[hid]]
        o = np.log(np.maximum(q.numpy()[h, top[h]], 1e-9)).mean()
        s += f' | HIDDEN groups ({len(h)}): order alone names {np.mean(a[h] == top[h]):.3f} right, log-prob {o:.2f}'
    print(s + f' | {time.time()-t0:.0f}s', flush=True)
    return q


X = torch.zeros(6800, 6800)
Q, loc, _, _ = names(X, pic)
report('pictures', Q)
fl, fr = torch.ones(6800, N) / 6800, torch.ones(6800, N) / 6800
col = pl.clamp_min(0)
for it in range(IT):
    A = torch.zeros(6800, N)                                       # local factor by place
    A[:, col[ok]] = loc[:, ok].exp()
    A.div_(A.sum(0, keepdim=True).clamp_min(1e-20))
    x = fl * A
    x = .98 * x / x.sum(0, keepdim=True).clamp_min(1e-30) + .02 / 6800
    fl = torch.cat([torch.ones(6800, 1) / 6800, (E.T @ x)[:, :-1]], 1)
    x = fr * A
    x = .98 * x / x.sum(0, keepdim=True).clamp_min(1e-30) + .02 / 6800
    fr = torch.cat([(E @ x)[:, 1:], torch.ones(6800, 1) / 6800], 1)
    del x
    c_ = np.flatnonzero(cut)                                       # nothing is known across a break of the sequence
    fl[:, c_] = 1.
    fr[:, c_[1:] - 1] = 1.
    fl.div_(fl.mean(0, keepdim=True)), fr.div_(fr.mean(0, keepdim=True))
    ev = (fl + .03).log() + (fr + .03).log()
    X = torch.zeros(6800, 6800)
    X[:, ok] = ev[:, col[ok]]
    Q, loc, full, G_ = names(X, pic)
    report(it + 1, Q)
b = full.exp()
k = b.argmax(1)
print(f'{m}_{j}: trials with a settled place (> .9) {float((b.amax(1) > .9).float().mean()):.3f}', flush=True)
if 'save' in opt:
    where = torch.where(ok[k], pl[k], torch.full_like(k, -1))
    np.savez(D + f"exp259_overnight/{opt.get('out', 't1place')}_{m}_{j}.npz", Q=Q.exp().numpy().astype('f4'), order=G_.numpy().astype('f4'), place=where.numpy(), p=b.amax(1).numpy(), trial=np.load(T + f'trial_{m}_{j}.npy'), seq=seq)
