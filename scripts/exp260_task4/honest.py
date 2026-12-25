"""EXP260: the best practice image for the kept-out characters, with the error model of dec.py fitted (a) on the same characters, as until now, (b) on the other four fifths. Official OCF on all 343.
usage: honest.py mouse enc images kinds M,M,... shr,shr,..."""
import multiprocessing as mp, sys, time
import numpy as np
import ocfdiff


def main():
    import torch
    from dec import T
    t0 = time.time()
    m, enc, images, kinds, Ms, sh = sys.argv[1:7]
    dev = 'cuda'
    g = lambda x: torch.as_tensor(np.asarray(x), device=dev).float()
    p, e = np.load(T / f'{images}.npz'), np.load(T / f'e_{m}_6{enc}.npz')
    img, use = p['images'], np.array([float(x) for x in kinds.split(',')])[p['kind']]
    tr, held, W = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4'), e['held'], g(e['W'])
    use[held] = 0
    w = np.flatnonzero(use > 0)
    pred = e['pred']
    P = torch.cat([g(pred[w[i:i + 20000]]) @ W for i in range(0, len(w), 20000)])
    Ph = g(pred[held]) @ W
    c = P[:2405].mean(0)
    V = torch.linalg.eigh(torch.cov((P[::3] - c).T).double())[1].flip(1).float()
    K = tr.shape[1]
    Y, P, Ph = (g(tr[held].mean(1)) @ W - c) @ V, (P - c) @ V, (Ph - c) @ V
    noise = ((g(tr[held] - tr[held].mean(1, keepdims=True)) @ W @ V)**2).sum((0, 1)) / (343 * (K - 1))
    fold = torch.as_tensor(np.random.default_rng(3).permutation(343) % 5, device=dev)
    res, names = [], []

    def best(M, shr, fit, q, T_=None):
        a, b, n = Ph[fit][:, :M], Y[fit][:, :M], noise[:M]
        am, bm = a.mean(0), b.mean(0)
        cov, var = ((a - am) * (b - bm)).mean(0), ((a - am)**2).mean(0)
        k = 30 / len(a)
        s = ((cov + k * var.mean() * cov.sum() / var.sum()) / (var + k * var.mean())).clamp(0, 1.5)
        r = b - bm - s * (a - am)
        C = r.T @ r / len(a)
        C = (1 - shr) * C + shr * torch.diag(C.diag()) - torch.diag(n / K)
        l, B = torch.linalg.eigh(C.double())
        S = (B * l.clamp_min(1e-4)) @ B.T + torch.diag(n / K).double()
        L = torch.linalg.cholesky(torch.linalg.inv(S)).float()
        X = (s * (P[:, :M] - am) + bm) @ L
        return (Y[q][:, :M] @ L @ X.T - .5 * (X**2).sum(1)).argmax(1)
    for M in map(int, Ms.split(',')):
        for shr in map(float, sh.split(',')):
            M = min(M, P.shape[1])
            alls = torch.ones(343, dtype=torch.bool, device=dev)
            a, b = best(M, shr, alls, alls), torch.zeros(343, dtype=torch.long, device=dev)
            for f in range(5):
                b[fold == f] = best(M, shr, fold != f, fold == f)
            res += [(img[w[x.cpu().numpy()]] >= 128).astype('f4') for x in (a, b)]
            names.append((M, shr))
    print(f'choices made {time.time() - t0:.0f}s', flush=True)
    y = (img[held] >= 128).astype('f4')
    s = ocfdiff.fast(np.concatenate(res), np.tile(y, (len(res), 1, 1))).reshape(len(res), 343)
    for i, n in enumerate(names):
        print(f'{m} {images} directions {n[0]}, diagonal {n[1]}: errors from the same characters {s[2 * i].mean():.2f}, from others {s[2 * i + 1].mean():.2f} +- {s[2 * i + 1].std() / 343**.5:.2f} | {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
