"""EXP260 analysis, rehearsal only: would the true character win if it were among the practice images? Compares the likelihood of the true image with the 60,000 others.
The true images enter only here. Vision features of the 340 images are computed on the CPU, the regression is repeated from the saved predictions (least squares on the pool, exact because the map is linear).
usage: truthll.py mouse recording enc"""
import sys
import numpy as np
import torch
from dec import R, T, data
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_blocks as B
import v10_encoder as E
m, j, enc = sys.argv[1], int(sys.argv[2]), sys.argv[3]
torch.set_num_threads(4)
t1 = np.load(R / 'runs/exp257_t1_clean/t1_order.npz')
truth = t1['images'][t1['top'][(0 if m == 'mice1' else 4) + j - 1]]
ck = torch.load(R / 'runs/exp252_neuroclip_t3/cross_sd0.pt', weights_only=False)
fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True)
q = E.V6CrossMouseModel(ck['specs'], in_ch=fe.out_ch, use_sp_resid=True)
q.load_state_dict(ck['state'])
q.eval()
im = np.concatenate([np.load(T / 'pool.npz')['images'][:4000], truth])
torch.manual_seed(0)
o = []
with torch.no_grad():
    for i in range(0, len(im), 128):
        f32, f16 = q.core(fe(torch.as_tensor(im[i:i + 128].astype('f4') / 255)[:, None]))
        a = torch.cat([sum(q.readouts[k].forward_single(f32, f16, sess_idx=s) for s in range(4)).flatten(1) / 4 for k in ('mice1', 'mice2')], 1)
        o.append(torch.cat([a, torch.nn.functional.avg_pool2d(f16.reshape(len(f16), 128, 16, 16), 2).flatten(1)[:, ::6] * 3], 1).numpy())
X = np.concatenate(o).astype('f8')
d = data(m, j, enc, 300)
mu, sd = X[:4000].mean(0), X[:4000].std(0).clip(1e-6)
X = (X - mu) / sd
Y = d['P'][:4000]
K = X[:3500] @ X[:3500].T
co = np.linalg.solve(K + 3 * X.shape[1] * np.eye(3500) * .003, Y[:3500] - Y.mean(0))
P = Y.mean(0) + X[3500:] @ (X[:3500].T @ co)
print('copy of the regression, correlation on images not used:', np.corrcoef(P[:500].ravel(), Y[3500:].ravel())[0, 1].round(4))
P = P[500:]
S = d['H'] @ d['H'].T + np.diag(d['noise']**2 / 20)
L = np.linalg.cholesky(np.linalg.inv(S.astype('f8')))
f = lambda a, b: -.5 * ((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T)
Q0 = d['Q']
off = Q0.mean(0) - d['P'][:4000].mean(0)
print('offset of the test block, in units of the noise of a 20-trial average: root mean square', np.sqrt((off**2 / (d['noise']**2 / 20)).mean()).round(2), 'first directions', (off / (d['noise'] / 20**.5))[:6].round(1))
gain = ((Q0 - Q0.mean(0))**2).sum(0).clip(1e-9)
for name, Q in (('as is', Q0), ('offset removed', Q0 - off), ('offset half removed', Q0 - .5 * off)):
    a, b, c = Q @ L, d['P'] @ L, P @ L
    l1, l2 = f(a, b), f(a, c)
    own = np.diag(l2)
    print(f'{m} {j} {name}: the true character beats all practice images in {np.mean(own > l1.max(1)):.2f}; median number ahead of it {np.median((l1 > own[:, None]).sum(1)):.0f}; best of the 340 true ones {np.mean(l2.argmax(1) == np.arange(340)):.2f}; lead {np.mean(own - l1.max(1)):.1f}')
E_ = Q0 - off - P
print('variance of measured minus predicted, true characters, per direction / assumed:', ((E_**2).mean(0) / np.diag(S)).round(2)[:12], 'mean', ((E_**2).mean(0) / np.diag(S)).mean().round(2))
sl = (P - P.mean(0)) * (Q0 - Q0.mean(0))
print('slope of measured on predicted, first directions', (sl.sum(0) / ((P - P.mean(0))**2).sum(0))[:12].round(2))
np.save(T / f'shift_{m}_{j}{enc}.npy', (Q0 - P).mean(0).astype('f4'))        # average difference in the test block, used by dec2.py fix=1 (rehearsal only)
