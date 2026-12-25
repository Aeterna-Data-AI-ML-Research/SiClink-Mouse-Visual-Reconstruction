"""EXP256: character templates smoothed over similar images (Gaussian process on the image kernel), for grouped trials of an unlabelled session.
usage: tmpl.py mouse session   prints accuracy and calibration on a labelled session (rehearsal)"""
import sys, numpy as np, torch
from nce import Rec, OUT, dev; from groups import win, templates, sink, lse; from evoked import image_kernel; from passchain import G
def scores(X, q, m, use, s_img=1., s_own=.4, reps=4, dims=300, log=None):
    mu, n, C = templates(m, use); e, v = torch.linalg.eigh(C + .02 * torch.eye(len(C), dtype=torch.double)); W = (v @ torch.diag(e**-.5) @ v.T).float().to(dev); y = torch.zeros(G, X.shape[1], device=dev).index_add_(0, q, X) / reps; y, u = (y - y.mean(0)) @ W, (mu - mu.mean(0)) @ W
    Kx = image_kernel()[:G, :G].double(); H = torch.eye(G, dtype=torch.double) - 1 / G; Kx = H @ Kx @ H; Kx = Kx / Kx.diagonal().mean(); cu = (u.T @ u / G).cpu().double() - torch.eye(len(C), dtype=torch.double) / n; e, v = torch.linalg.eigh(cu); v = v[:, -dims:].float().to(dev); e = e[-dims:].clamp_min(2e-3); y, u = y @ v, (u @ v).cpu().double()
    # signal of dimension d: variance e_d, split between image part and own part; solve in the eigenbasis of the kernel
    w, V = torch.linalg.eigh(Kx); w = w.clamp_min(0); a = s_img / (s_img + s_own); prior = (a * w[:, None] + (1 - a)) * e[None]; Vu = V.T @ u; post = V @ (prior / (prior + 1 / n) * Vu); var = (V**2) @ (prior * (1 / n) / (prior + 1 / n))  # posterior mean and variance of the true response
    M, D = post.float().to(dev), var.float().to(dev) + 1 / reps; return (y**2 @ (-.5 / D).T) + y @ (M / D).T - .5 * (M**2 / D).sum(1) - .5 * torch.log(D).sum(1)
if __name__ == '__main__':
    m, js = sys.argv[1], int(sys.argv[2]); r = Rec(m, js); k = np.where(np.asarray(r.kind) == 0)[0]; lab = np.asarray(r.label)[k]; k = k[np.argsort(lab, kind='stable')]; X = win(r)[torch.as_tensor(k, device=dev)]; q = torch.arange(len(k), device=dev) // 4; use = [j for j in (1, 2, 3, 4) if j != js]; ar = torch.arange(G, device=dev)
    for si, so in ((1., 1.), (1., .3), (1., .1), (1., 3.)):
        for dims in (100, 400):
            L = scores(X, q, m, use, si, so, dims=dims); o = []
            for t in (.2, .35, .5, .7, 1.): R = sink(L * t); o.append(f'{t}: {float(torch.log2(R[ar, ar].clamp_min(1e-9)).mean()) + np.log2(G):.2f} bits, claims {float(R.amax(1).mean()):.2f}, right {100 * float((R.argmax(1) == ar).float().mean()):.1f}%')
            print(m, js, f'image {si} own {so} dims {dims} |', ' | '.join(o), flush=True)
