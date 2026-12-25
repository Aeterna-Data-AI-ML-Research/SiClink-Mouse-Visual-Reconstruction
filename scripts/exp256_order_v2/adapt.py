"""EXP256: adapt the image decoder to the Task 2 session itself. Neural side: embeddings of our NeuroCLIP models and the whitened responses, averaged over the four
trials of a group. Character side: image embeddings of the same models, templates from the other sessions, image-kernel components.
A ridge map character -> neural side is learned from the solver's current answer (cross-fitted over groups, so a group never teaches its own score).

usage: adapt.py feats            compute and save the features (t2_ad_{mouse}.npz)
       adapt.py test             mouse 1: how much adaptation could give with right and with partly wrong labels
       adapt.py run mouse groups_file out_file   new start file from the current answer"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from nce import Rec, OUT, dev
from groups import win, sink, templates, lse
from passchain import G

ar = torch.arange(G, device=dev)


def feats():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp252_neuroclip_t3'))
    from nc import B, OUT as X2, N, DEV, pictures
    from evoked import image_kernel
    raw = torch.as_tensor(pictures()[1], device=DEV)
    ac = lambda: torch.autocast(torch.device(DEV).type, dtype=torch.bfloat16)
    for m in ('mice1', 'mice2'):
        t0 = time.time()
        d = np.load(OUT / f't2_ncfeat_{m}.npz')
        Z, V = [], []
        cks = [(f'm_{m}_anscombe_full_sd2_t1', 4), (f'm_{m}_anscombe_sd1_t1', 3), (f'm_{m}_anscombe_sd0', 3)] + ([(f'm_{m}_anscombe_full_sd4_t1', 4)] if m == 'mice2' else [])
        for ck, R in cks:
            fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV)
            c = torch.load(X2 / f'{ck}.pt', weights_only=False)
            X, A = torch.as_tensor(d[f'X{R}'], device=DEV).float(), torch.as_tensor(d['A'], device=DEV).float()
            net = B.NeuroCLIPNet(X.shape[3], 12, 4, in_ch_vis=fe.out_ch).to(DEV)
            net.load_state_dict(c['state_dict'])
            net.eval()
            with torch.inference_mode():
                z = 0
                for q in range(4):
                    with ac():
                        e = torch.cat([net.encode_neural(X[i:i + 256, q], A[i:i + 256, q], sess_idx=None) for i in range(0, N, 256)]).float()
                    z = z + torch.nn.functional.normalize(e, dim=-1) / 4
                v = 0
                for y, x in np.asarray(c['shifts']).tolist():
                    with ac():
                        e = torch.cat([net.encode_visual(fe(B.warp_raw_bicubic(raw[i:i + 256], torch.tensor(float(y), device=DEV), torch.tensor(float(x), device=DEV)))) for i in range(0, N, 256)]).float()
                    v = v + torch.nn.functional.normalize(e, dim=-1) / 4
            Z.append(z.cpu().numpy())
            V.append(v.cpu().numpy())
        r = Rec(m, 5)
        X = win(r)
        q = torch.as_tensor(np.asarray(r.label), device=dev)
        mu, n, C = templates(m, [1, 2, 3, 4])
        e, v = torch.linalg.eigh(C + .02 * torch.eye(len(C), dtype=torch.double))
        W = (v @ torch.diag(e**-.5) @ v.T).float().to(dev)
        y = torch.zeros(G, X.shape[1], device=dev).index_add_(0, q, X) / 4
        K = image_kernel()[:G, :G].double()
        H = torch.eye(G, dtype=torch.double) - 1 / G
        w, u = torch.linalg.eigh(H @ K @ H)
        np.savez(OUT / f't2_ad_{m}.npz', Z=np.concatenate(Z, 1), V=np.concatenate(V, 1), nz=len(Z), y=(y @ W).cpu().numpy(), t=(mu @ W).cpu().numpy(), k=(u[:, -200:] * w[-200:].sqrt()).numpy())
        print(m, 'features', f'{time.time()-t0:.0f}s', flush=True)


def pcs(x, k):
    x = x - x.mean(0)
    e, v = torch.linalg.eigh((x.T @ x / len(x)).cpu().double())
    return x @ v[:, -k:].float().to(dev), e[-k:].float().to(dev)


class Data:
    def __init__(s, m, dz=160, dy=100):
        d = np.load(OUT / f't2_ad_{m}.npz')
        g = lambda k: torch.as_tensor(d[k].astype('f4'), device=dev)
        z, _ = pcs(g('Z') * 10, dz)
        y, _ = pcs(g('y'), dy)
        s.Y = torch.cat([z / z.std(), y / y.std()], 1)
        v, _ = pcs(g('V') * 10, dz)
        t, _ = pcs(g('t'), dy)
        k = g('k')
        s.V = torch.cat([v / v.std(), t / t.std(), k / k.std() * .5], 1)
        s.Y, s.V = s.Y - s.Y.mean(0), s.V - s.V.mean(0)


def adapt(D, R, lam=300., shrink=.2, folds=6, seed=0, sharp=None):
    """log-likelihood [group, character] from a map learned on the other folds with soft labels R"""
    f = torch.as_tensor(np.random.default_rng(seed).permutation(G) % folds, device=dev)
    L = torch.zeros(G, G, device=dev)
    c, h = R.max(1)
    for k in range(folds):
        a = f != k
        w = c[a]**2
        X, Y = D.V[h[a]], D.Y[a]
        A = ((X * w[:, None]).T @ X).cpu().double() + lam * torch.eye(X.shape[1], dtype=torch.double)
        B = torch.linalg.solve(A, ((X * w[:, None]).T @ Y).cpu().double()).float().to(dev)
        E = Y - X @ B
        S = ((E * w[:, None]).T @ E / w.sum()).cpu().double()
        S = (1 - shrink) * S + shrink * torch.diag(S.diagonal())
        iv = torch.linalg.inv(S).float().to(dev)
        M = D.V @ B
        L[f == k] = D.Y[f == k] @ iv @ M.T - .5 * ((M @ iv) * M).sum(1)
    return L


def report(S, t, name):
    o = []
    for q in (.2, .35, .5, .7, 1.):
        R = sink(S * q)
        o.append(f'{q}: {float(torch.log2(R[ar, t].clamp_min(1e-9)).mean()) + np.log2(G):.2f} bits, right {100 * float((R.argmax(1) == t).float().mean()):.1f}%')
    print(name, '|', ' | '.join(o), flush=True)


def corrupt(t, acc, em):
    """labels as from a solver with this accuracy: wrong ones are plausible characters from the start"""
    g = np.random.default_rng(4)
    R = torch.zeros(G, G, device=dev)
    wrong = torch.multinomial(em.exp().cpu(), 1)[:, 0].to(dev)
    keep = torch.as_tensor(g.random(G) < acc, device=dev)
    R[ar, torch.where(keep, t, wrong)] = 1.
    return R


if __name__ == '__main__':
    if sys.argv[1] == 'feats':
        feats()
    elif sys.argv[1] == 'test':
        t = torch.as_tensor(np.load(OUT / 'groups_mice1_5.npz')['R'].astype('f4').argmax(1), device=dev)
        em = torch.as_tensor(np.load(OUT / 't2_em_mice1.npy'), device=dev)
        report(em, t, 'start')
        D = Data('mice1')
        full = torch.nn.functional.one_hot(t, G).float()
        for lam in (30., 300., 3000.):
            L = adapt(D, full, lam)
            report(L, t, f'adapted, right labels, ridge {lam:.0f}')
        for acc in (.6, .4):
            L = adapt(D, corrupt(t, acc, em), 300.)
            report(L, t, f'adapted, {acc:.0%} right labels')
            for b in (.15, .3, .5):
                report(em + b * L, t, f'   start + {b} x adapted')
    else:
        m, src, out = sys.argv[2:5]
        R = torch.as_tensor(np.load(OUT / src)['R'].astype('f4'), device=dev)
        b = float(sys.argv[5]) if len(sys.argv) > 5 else .3
        em = torch.as_tensor(np.load(OUT / f't2_em_{m}.npy'), device=dev)
        L = adapt(Data(m), R / R.sum(1, keepdim=True), 300.)
        N = torch.log(sink(em + b * L) + 1e-7)
        print(m, 'certainty', float(em.exp().amax(1).mean()), '->', float(N.exp().amax(1).mean()))
        np.save(OUT / out, N.cpu().numpy())
