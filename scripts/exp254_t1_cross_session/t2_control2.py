"""EXP254: as t2_control.py, but weights are fit with known truth on the mouse's other three held-out days (conditional logit)."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp252_neuroclip_t3'))
from siclink.exp121_core.common import fold_ctx
from fuse4 import sink, util, fit, simbank, blur_unit
from nc import pictures
torch.set_num_threads(4); R = Path('runs/exp231_t2_cnn_fusion'); U = util(); n = 2408; ar = torch.arange(n); pix = (pictures()[0] >= 128).astype('f4'); bank = [torch.as_tensor(b) for b in simbank()]


def img(v, ids):
    c = [8 * b[ids[v]] @ b[ids].T for b in bank]; return torch.stack(c + [(torch.as_tensor(v)[:, None] == ar[None]).float()])


for m in ('mice1', 'mice2'):
    D = []
    for f in range(4):
        ids = np.asarray(fold_ctx(f)['ids']); A = torch.as_tensor(np.load(R / f'f{f}/exp192_{m}_d3.npz')['L']); B = torch.as_tensor(np.asarray(np.load(R / f'f{f}/cnn_{m}_outer.npy'), 'f4')).reshape(n, n)
        D.append((ids, U[ids][:, ids], A / A.std(), B / B.std()))
    oc = lambda k, a: float(D[k][1][a, ar].mean()); res = []
    def run(X):
        out = []
        for k in range(4):
            w = fit([X[i] for i in range(4) if i != k]); p = sink(torch.tensordot(w.float(), X[k], 1)); out.append((p @ D[k][1].T).argmax(1))
        return out, w
    a, wa = run([d[2][None] for d in D]); b, wb = run([d[3][None] for d in D]); I = [img(x.numpy(), d[0]) for x, d in zip(a, D)]
    both, w2 = run([torch.stack([d[2], d[3]]) for d in D]); mix, w3 = run([torch.cat([d[3][None], i]) for d, i in zip(D, I)]); only, w4 = run(I)
    g = lambda x: np.array([oc(k, x[k]) for k in range(4)])
    print(m, 'EXP192', g(a).round(2), 'CNN', g(b).round(2)); print('   both full scores', g(both).round(2), 'gain', (g(both) - g(a)).round(2)); print('   EXP192 picks + CNN scores', g(mix).round(2), 'gain', (g(mix) - g(a)).round(2), 'mean', (g(mix) - g(a)).mean().round(3), 'weights', w3.numpy().round(2).tolist(), flush=True)
