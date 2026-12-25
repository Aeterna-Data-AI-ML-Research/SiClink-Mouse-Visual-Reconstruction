"""EXP259: names Task 1 groups from the responses to the same character in the OTHER recordings, of the same mouse and of the other one.

Linear map learned on the 2,748 training characters (their responses are 4-trial means, those of Task 1 are 20-trial means: the extra noise is taken out of the fit, eiv=1).
Everything is judged on groups whose name is settled by the picture evidence (> .95), and on 340 training characters the map has not seen.     usage: t1map.py [save=1]"""
import sys
import numpy as np
D = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/'
opt = dict(q.split('=') for q in sys.argv[1:])
Z = [np.load(D + f'exp259_overnight/t1compact_{m}.npz') for m in ('mice1', 'mice2')]
TR = np.concatenate([z['train'] for z in Z]).astype('f8')     # [8, 2748, 4, 80]
T1 = np.concatenate([z['t1'] for z in Z]).astype('f8')         # [8, 340, 20, 80]
f = np.load(D + 'exp257_t1_clean/t1_fused.npz')
post, top = f['post'].astype('f8'), f['top']
N, ar = 2748, np.arange(340)
val = np.random.default_rng(0).permutation(N)[:340]
fit = np.setdiff1d(np.arange(N), val)
X = TR.mean(2)                                                  # 4-trial means
Y1 = T1.mean(2)
# Task 1 responses by character: average over the groups weighted by their probability
P = post / post.sum(1, keepdims=True)
S1 = np.einsum('rgc,rgk->rck', P, Y1)


def model(r, src, nx, ny, eiv, lam):
    x = np.concatenate([X[s][:, :nx] for s in src], 1)
    y = X[r][:, :ny]
    x, y = x - x[fit].mean(0), y - y[fit].mean(0)
    I = np.eye(x.shape[1])

    def solve(k):
        A = x[k].T @ x[k] / len(k) - (eiv * (1 / 4 - 1 / 20)) * I
        e, v = np.linalg.eigh(A)
        A = (v * np.maximum(e, .02)) @ v.T
        return np.linalg.solve(A + lam * I, x[k].T @ y[k] / len(k))
    fold = np.arange(len(fit)) % 5
    E = 0
    for h in range(5):
        w = solve(fit[fold != h])
        q = y[fit[fold == h]] - x[fit[fold == h]] @ w
        E = E + q.T @ q / len(fit)
    w = solve(fit)
    core = E - w.T @ w / 4 - np.eye(ny) / 4                      # what remains without any trial noise
    return w, core, x, y


def ll(a, b, C):
    e, v = np.linalg.eigh(C)
    L = v / np.sqrt(np.maximum(e, .02))
    a, b = a @ L, b @ L
    return -.5 * ((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T)


def temper(L, t, ok):
    L = L - L.max(1, keepdims=True)
    return max((np.mean(q * L[ok, t[ok]] - np.log(np.exp(q * L[ok]).sum(1))), q) for q in np.geomspace(.05, 2, 30))


if __name__ == '__main__':
    out = np.zeros((8, 340, 340))
    for name in ('same mouse', 'other mouse', 'both'):
        for eiv in (0, 1):
            for nx, lam in ((40, .1), (80, .1), (80, .3)):
                res = []
                for r in range(8):
                    src = [s for s in range(8) if s != r and (name == 'both' or (s // 4 == r // 4) == (name == 'same mouse'))]
                    w, core, x, y = model(r, src, nx, 60, eiv, lam)
                    I = np.eye(60)
                    Lv = ll(y[val], x[val] @ w, core + w.T @ w / 4 + I / 4)
                    L = ll(Y1[r][:, :60], np.concatenate([S1[s][:, :nx] for s in src], 1) @ w, core + w.T @ w / 20 + I / 20)
                    ok = np.flatnonzero(post[r].max(1) > .95)
                    b, t = temper(L, top[r], ok)
                    bv, tv = temper(Lv, ar, ar)
                    res.append(((Lv.argmax(1) == ar).mean(), (L.argmax(1) == top[r])[ok].mean(), b, t, tv))
                    if name == 'both' and eiv == 1 and nx == 80 and lam == .1:
                        out[r] = tv * (L - L.max(1, keepdims=True))
                a, b = np.array(res)[:4].mean(0), np.array(res)[4:].mean(0)
                print(f'{name:11s} eiv {eiv} axes {nx} ridge {lam} (mouse 1 / mouse 2): unseen training characters right {a[0]:.3f} / {b[0]:.3f} | settled Task 1 groups right {a[1]:.3f} / {b[1]:.3f}, '
                      f'log-prob {a[2]:.3f} / {b[2]:.3f}, scale {a[3]:.2f} / {b[3]:.2f} (training {a[4]:.2f} / {b[4]:.2f})', flush=True)
    if 'save' in opt:
        np.savez(D + 'exp259_overnight/t1map.npz', L=out)
