"""EXP261: imgs.py score for a decode with one name per mouse and an existing generator. Official OCF of the hidden trials: chosen character, generated image, and the certainty below which the generated image is used
(chosen on the other three recordings of the same mouse, reported on the one left out).      usage: imgs2.py NAME_mouse1,NAME_mouse2 GENERATOR SAVE  -> imgs_{SAVE}.npz"""
import sys
import multiprocessing as mp
import numpy as np
sys.path.insert(0, '../exp252_neuroclip_t3')
from imgs import OUT, X2, G, M, hidden, sparse, dense

if __name__ == '__main__':
    import torch
    from ocf_table import pix
    from score_actions import cpu_images
    from synth import Net, Basis, DEV
    names, gen, save = sys.argv[1].split(','), sys.argv[2], sys.argv[3]
    net = Net(v2=True).to(DEV)
    net.load_state_dict(torch.load(X2 / f'synth_{gen}_sd0.pt', map_location=DEV))
    net.eval()
    B = Basis(True)
    U = np.load(X2 / 'table2.npy').astype('f4')
    A, S, T, mx, top = [], [], [], [], []
    for m, name in zip(M, names):
        for j in range(1, 5):
            q = dense(*sparse(np.load(OUT / f'ctx_{name}_{m}_{j}.npy', mmap_mode='r')[G:]))
            h = hidden(m, j)
            assert len(q) == len(h)
            with torch.no_grad():
                S.append(np.concatenate([(net(B(torch.as_tensor(q[i:i + 64], device=DEV))) * 255).round().byte().cpu().numpy() for i in range(0, len(q), 64)]))
            A.append(np.where(q.max(1) > .5, q.argmax(1), (q @ U.T).argmax(1)))
            T.append(h); mx.append(q.max(1)); top.append((q.argmax(1) == h).mean())
    n = [len(t) for t in T]
    A, S, T, mx = (np.concatenate(q) for q in (A, S, T, mx))
    job = [(S[i:i+48].astype('f4') / 255, pix[T[i:i+48]]) for i in range(0, len(T), 48)] + [(pix[A[i:i+48]], pix[T[i:i+48]]) for i in range(0, len(T), 48)]
    with mp.get_context('spawn').Pool(6) as p:
        o = np.concatenate(p.map(cpu_images, job, chunksize=2))
    s, g = o[:len(T)], o[len(T):]
    b = np.repeat(np.arange(8), n)
    cuts = np.r_[0, np.quantile(mx, np.linspace(.03, 1, 40)), 2]
    pick = lambda k: float(cuts[int(np.argmax([np.where(mx[k] < c, s[k], g[k]).mean() for c in cuts]))])
    use = np.zeros(len(T), bool)
    for k in range(8):
        use[b == k] = mx[b == k] < pick((b // 4 == k // 4) & (b != k))
    best = [pick(b // 4 == k) for k in (0, 1)]
    np.savez(OUT / f'imgs_{save}.npz', s=s, g=g, mx=mx, T=T, A=A, cuts=best)
    f = lambda x: f'{np.mean([x[b == k].mean() for k in range(8)]):.2f}  mice {[round(float(np.mean([x[b == k].mean() for k in r])), 2) for r in (range(4), range(4, 8))]}'
    print(save, 'named right', [round(100 * float(t), 1) for t in top])
    print('chosen character ', f(g)); print('generated image  ', f(s)); print('mixed, honest cut', f(np.where(use, s, g)), f'generated {use.mean():.0%}; cuts {np.round(best, 3)}')
    d = np.where(use, s - g, 0)
    for r in (0, 1):
        k = b // 4 == r
        print(f'mouse {r + 1}: mixed against chosen {d[k].mean():+.3f} +- {d[k].std() / k.sum()**.5:.3f}')
