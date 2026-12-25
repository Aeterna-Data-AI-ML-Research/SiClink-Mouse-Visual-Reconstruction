"""EXP256: from answers to images, judged with the official OCF on the hidden trials of the rehearsal.
  imgs.py save NAME            ctx_{NAME}_{mouse}_{1..4}.npy -> post_x{NAME}_* for the image generator (synth.py), hidden rows included
  imgs.py score NAME [SYNTH]   official OCF of the hidden trials: best single character, generated image, and the gate between them (cut chosen on the other recordings)"""
import sys
import multiprocessing as mp
import numpy as np
sys.path.insert(0, '../exp252_neuroclip_t3')
from nce import OUT
X2 = OUT.parent / 'exp252_neuroclip_t3'
G, M = 2748, ('mice1', 'mice2')
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])

TOP = 64


def sparse(R):
    """the 64 likeliest characters of every answer, as shipped to the notebook"""
    R = np.maximum(R.astype('f4'), 0)
    R /= R.sum(1, keepdims=True)
    t = np.argsort(-R, 1, kind='stable')[:, :TOP]
    return t.astype('i2'), np.take_along_axis(R, t, 1).astype('f2')


def dense(t, p):
    P = np.zeros((len(t), G), 'f4')
    np.put_along_axis(P, t.astype(int), p.astype('f4'), 1)
    return P / P.sum(1, keepdims=True)


if __name__ == '__main__':
    cmd, name = sys.argv[1:3]
    if cmd == 'save':  # x{NAME}: every answer; y{NAME}: the uncertain ones, to train the generator on
        for m in M:
            for j in range(1, 5):
                P = dense(*sparse(np.load(OUT / f'ctx_{name}_{m}_{j}.npy')))
                np.save(X2 / f'post_x{name}_{m}_{j-1}.npy', P.astype('f2'))
                np.save(X2 / f'post_y{name}_{m}_{j-1}.npy', P[P.max(1) < .93].astype('f2'))
        sys.exit()
    from ocf_table import pix
    from score_actions import cpu_images
    syn = np.load(X2 / f'synth_{sys.argv[3] if len(sys.argv) > 3 else "x" + name + "_sd0"}.npz')['images']
    U = np.load(X2 / 'table2.npy').astype('f4')
    A, S, T, mx, top, at = [], [], [], [], [], 0
    for m in M:
        for j in range(1, 5):
            R = np.load(OUT / f'ctx_{name}_{m}_{j}.npy', mmap_mode='r')
            q = dense(*sparse(R[G:]))
            h = hidden(m, j)
            S.append(syn[at + G:at + len(R)])
            at += len(R)
            A.append(np.where(q.max(1) > .5, q.argmax(1), (q @ U.T).argmax(1)))
            T.append(h)
            mx.append(q.max(1))
            top.append((q.argmax(1) == h).mean())
    n = [len(t) for t in T]
    A, S, T, mx = (np.concatenate(q) for q in (A, S, T, mx))
    job = [(S[i:i+48].astype('f4') / 255, pix[T[i:i+48]]) for i in range(0, len(T), 48)] + [(pix[A[i:i+48]], pix[T[i:i+48]]) for i in range(0, len(T), 48)]
    with mp.get_context('spawn').Pool(4) as p:
        o = np.concatenate(p.map(cpu_images, job, chunksize=2))
    s, g = o[:len(T)], o[len(T):]
    b = np.repeat(np.arange(8), n)
    cuts = np.r_[0, np.quantile(mx, np.linspace(.03, 1, 40)), 2]
    use = np.zeros(len(T), bool)
    for k in range(8):
        o = (b // 4 == k // 4) & (b != k)
        use[b == k] = mx[b == k] < cuts[int(np.argmax([np.where(mx[o] < c, s[o], g[o]).mean() for c in cuts]))]
    best = [float(cuts[int(np.argmax([np.where(mx[b // 4 == k] < c, s[b // 4 == k], g[b // 4 == k]).mean() for c in cuts]))]) for k in (0, 1)]
    np.savez(OUT / f'imgs_{name}.npz', s=s, g=g, mx=mx, T=T, A=A, cuts=best)
    f = lambda x: f'{np.mean([x[b == k].mean() for k in range(8)]):.2f}  by recording {[round(float(x[b == k].mean()), 1) for k in range(8)]}'
    print(name, 'named right', [round(100 * float(t), 1) for t in top])
    print('best single character ', f(g))
    print('generated image       ', f(s))
    print('gate                  ', f(np.where(use, s, g)), f'generated {use.mean():.0%}; cuts on all recordings {np.round(best, 3)}')
    for lo, hi in ((0, .1), (.1, .2), (.2, .35), (.35, .5), (.5, .7), (.7, .9), (.9, 1.1)):
        k = (mx >= lo) & (mx < hi)
        if k.any():
            print(f'  certainty {lo}-{hi}: {k.mean():.1%} of trials, single {g[k].mean():.1f}, generated {s[k].mean():.1f}')
