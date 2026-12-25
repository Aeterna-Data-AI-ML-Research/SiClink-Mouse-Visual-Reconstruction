"""EXP259: every unit sees its own patch of the picture. Gaussian-process regression with a kernel that compares two characters only inside a Gaussian window (place and size chosen per unit).
Features: blurred pixels and stroke energy in four directions, on a 16 x 16 grid. Window: 9 x 9 places (also outside the picture), three sizes. Choice per unit and time window by leave-one-out error over characters.
Responses: averages over repeats (0-2 for tests, all known ones for use), effect of the neighbours removed (first part of t3gp.py).
writes runs/exp259_overnight/rfgp_{mouse}_{012|all}.npz: pred [2748, 6 * units] leave-one-out predictions in the units of the z-scored responses, and the chosen windows       usage: rfgp.py mouse 012|all [ref=1]"""
import sys
from pathlib import Path
import numpy as np
import torch
m, use = sys.argv[1:3]
sys.argv = ['t3gp.py', m, 'reh', 'g3h', 'none']
src = (Path(__file__).resolve().parent / 't3gp.py').read_text().split('# ---- unknown trials')[0]
exec(compile(src, 't3gp_head', 'exec'))
torch.set_num_threads(5)
ok = rep < 3 if use == '012' else np.ones(len(rep), bool)
Rz = Y - C @ B                                                             # z-scored responses without the neighbours' effect
n = np.bincount(cha[ok], minlength=G)
A = np.zeros((G, D))
np.add.at(A, cha[ok], Rz[ok])
A /= n.clip(1)[:, None]
A = torch.as_tensor(A - A.mean(0))
U = D // len(TW)

# ---- maps on a 16 x 16 grid
fm = [gaussian_filter(x, (0, s, s))[:, 2::4, 2::4] for s in (1.5, 3)]
b_ = gaussian_filter(x, (0, 1, 1))
gy, gx = np.gradient(b_, axis=(1, 2))
E4 = [gaussian_filter((gx * np.cos(th) + gy * np.sin(th))**2, (0, 2, 2))[:, 2::4, 2::4] for th in np.arange(4) * np.pi / 4]
E4 = [np.sqrt(e) for e in E4]
fm = [q / np.sqrt(((q - q.mean(0))**2).mean()) for q in fm] + [q / np.sqrt(np.mean([((e - e.mean(0))**2).mean() for e in E4])) / 2**.5 for q in E4]
M_ = torch.as_tensor(np.stack(fm, 1), dtype=torch.float32)                 # [G, maps, 16, 16]
yy, xx = torch.meshgrid(torch.arange(16.), torch.arange(16.), indexing='ij')
noise = torch.as_tensor(1. / n.clip(.5))
vn = torch.as_tensor(((Rz - np.asarray(A)[cha])[ok]**2).mean(0))            # variance of one trial, per number
lab = [(cy, cx, sg) for sg in (1.8, 3., 5.) for cy in np.linspace(-1, 16, 9) for cx in np.linspace(-1, 16, 9)]


def kern(cy, cx, sg):
    w = torch.exp(-((yy - cy)**2 + (xx - cx)**2) / (2 * sg**2)).sqrt()
    f = (M_ * w).flatten(1)
    f = f - f.mean(0)
    k = f @ f.T
    s = k.diagonal()
    d = (s[:, None] + s - 2 * k).clamp_min(0)
    k = torch.exp(-d / d.median()).double()
    r = k.mean(1)
    k = k - r[:, None] - r[None] + k.mean()
    return k / k.diagonal().mean()


def loo(K, h):
    """leave-one-out predictions of all numbers; h: signal variance over the noise of one trial"""
    Q = torch.linalg.inv(torch.linalg.cholesky(K * h + torch.diag(noise) + 1e-6 * torch.eye(G)))
    Ki = Q.T @ Q
    return A - (Ki @ A) / Ki.diagonal()[:, None]


wt = (1 / noise)[:, None]
tot = (wt * A**2).sum(0)
HS = (.01, .04)
err = torch.zeros(len(lab), len(HS), D)
best = torch.full((D,), 1e9, dtype=torch.double)
keep = torch.zeros(4, D, dtype=torch.long)
top = [[] for _ in range(3)]
val, idx = torch.full((3, D), 1e18, dtype=torch.double), torch.zeros(3, D, dtype=torch.long)
prd = torch.zeros(3, G, D, dtype=torch.float32)
for q, (cy, cx, sg) in enumerate(lab):
    K = kern(cy, cx, sg)
    for a, h in enumerate(HS):
        p = loo(K, h)
        e = (wt * (A - p)**2).sum(0)
        e = e.view(len(TW), U).sum(0).repeat(len(TW))                      # one window per unit, all times together
        # keep the three best windows of every unit
        for z_ in range(3):
            b_ = e < val[z_]
            if b_.any():
                for l in range(2, z_, -1):
                    val[l, b_], idx[l, b_], prd[l][:, b_] = val[l - 1, b_], idx[l - 1, b_], prd[l - 1][:, b_]
                val[z_, b_], idx[z_, b_], prd[z_][:, b_] = e[b_], q * 2 + a, p[:, b_].float()
                e = torch.where(b_, torch.full_like(e, 1e18), e)
    if q % 40 == 0:
        say('window', q, 'of', len(lab))
P_ = prd.mean(0).double()
ex = 1 - (wt * (A - P_)**2).sum() / tot.sum()
ex1 = 1 - (wt * (A - prd[0])**2).sum() / tot.sum()
glob = max(float(1 - (wt * (A - loo(torch.as_tensor(K_ / np.trace(K_) * G), h))**2).sum() / tot.sum()) for K_ in (Kf,) for h in HS)
gv = max(float(1 - (wt * (A - loo(torch.as_tensor(K_ / np.trace(K_) * G), h))**2).sum() / tot.sum()) for K_ in (Kv,) for h in HS)
say(f'{m} {use}: share of the averages explained for characters left out (noise included): own window {ex1:.4f}, mean of the three best windows {ex:.4f}; whole picture, same kind of features {glob:.4f}; NeuroCLIP features (not left out in their training) {gv:.4f}')
w = [lab[int(k) // 2] for k in idx[0, :U]]
print('   sizes chosen', {s: sum(q[2] == s for q in w) for s in (1.8, 3., 5.)}, '| places (row, column) of the first 12 units', [(round(float(q[0])), round(float(q[1]))) for q in w[:12]])
np.savez(R / f'runs/exp259_overnight/rfgp_{m}_{use}.npz', pred=P_.numpy().astype('f4'), one=prd[0].numpy(), idx=idx[:, :U].numpy())
