"""EXP258: official OCF of the hidden trials when the chosen character is drawn plainly (the generator changed the EXP256 score by 0.02 only, see imgs.py for the full version).
The choice is the likeliest character, or the one with the best expected score when nothing reaches 50%. usage: ocfquick.py mouse decode [decode2 ...]"""
import sys
import multiprocessing as mp
import numpy as np
sys.path.insert(0, '../exp252_neuroclip_t3')
from imgs import OUT, X2, G, hidden, sparse, dense

if __name__ == '__main__':
    from ocf_table import pix
    from score_actions import cpu_images
    m, names = sys.argv[1], sys.argv[2:]
    U = np.load(X2 / 'table2.npy').astype('f4')
    A, T = {n: [] for n in names}, []
    for j in range(1, 5):
        T.append(hidden(m, j))
        for n in names:
            q = dense(*sparse(np.load(OUT / f'ctx_{n}_{m}_{j}.npy', mmap_mode='r')[G:]))
            A[n].append(np.where(q.max(1) > .5, q.argmax(1), (q @ U.T).argmax(1)))
    n_ = [len(t) for t in T]
    T = np.concatenate(T)
    A = {n: np.concatenate(a) for n, a in A.items()}
    pairs, inv = np.unique(np.concatenate([np.stack([a, T], 1) for a in A.values()]), axis=0, return_inverse=True)  # no pair is scored twice
    with mp.get_context('spawn').Pool(4) as p:
        o = np.concatenate(p.map(cpu_images, [(pix[q[:, 0]], pix[q[:, 1]]) for q in np.array_split(pairs, max(1, len(pairs) // 48))], chunksize=2))
    o = o[inv.reshape(-1)].reshape(len(names), -1)
    b = np.repeat(np.arange(4), n_)
    for k, n in enumerate(names):
        d = o[k] - o[0]
        print(f'{m} {n:10s} official OCF {np.mean([o[k][b == i].mean() for i in range(4)]):.2f} {[round(float(o[k][b == i].mean()), 1) for i in range(4)]}, against the first {d.mean():+.2f} +- {d.std() / len(d)**.5:.2f}, exact {np.mean(A[n] == T):.3f}')
