"""EXP260, second method: which practice image explains the measured response best (Gaussian likelihood, prediction error and noise as in dec.py)?
Shows: the best image, and the image with the best expected likeness under the posterior (likeness = correlation of blurred images, a cheap stand-in for the OCF).
Rehearsal: the 340 Task 1 characters are not among the practice images, so 100 is impossible.      usage: best.py mouse recording [enc=] [temp=1]"""
import multiprocessing as mp
import sys
import time
import numpy as np
from scipy.ndimage import gaussian_filter
from dec import R, T, data, official


def main():
    m, j = sys.argv[1], int(sys.argv[2])
    arg = dict(a.split('=') for a in sys.argv[3:])
    t0 = time.time()
    d = data(m, j, arg.get('enc', ''), int(arg.get('M', 300)))
    p = np.load(T / 'pool.npz')
    img, kind = p['images'], p['kind']
    ok = np.ones(len(img), bool)
    ok[d['held']] = False
    S = d['H'] @ d['H'].T + np.diag(d['noise']**2 / 20)
    L = np.linalg.cholesky(np.linalg.inv(S.astype('f8')))
    a, b = d['Q'] @ L, d['P'] @ L
    ll = -.5 * ((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T)
    ll[:, ~ok] = -1e9
    t1 = np.load(R / 'runs/exp257_t1_clean/t1_order.npz')
    truth = t1['images'][t1['top'][(0 if m == 'mice1' else 4) + j - 1]]
    V = {'best practice image': img[ll.argmax(1)]}
    f = np.stack([gaussian_filter(x.astype('f4') / 255, 1.2)[::2, ::2].ravel() for x in img])
    f = (f - f.mean(1, keepdims=True))
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    for temp in (1., 3., 8.):
        q = ll / temp
        q = np.exp(q - q.max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        top = np.argsort(-q, 1)[:, :300]
        pick = []
        for i in range(len(q)):
            c = top[i]
            sim = (f[c] @ f[c].T).clip(0)**3
            pick.append(c[(sim @ q[i, c]).argmax()])
        V[f'best expected likeness, temperature {temp:.0f}'] = img[pick]
        if temp == 1:
            print('kinds of the picks', np.bincount(kind[pick], minlength=4), 'mean confidence', q.max(1).mean().round(3))
    n = lambda x: (lambda y: y / np.linalg.norm(y, axis=1, keepdims=True))((lambda y: y - y.mean(1, keepdims=True))(np.stack([gaussian_filter(v.astype('f4') / 255, 1.2)[::2, ::2].ravel() for v in x])))
    V['most similar practice image (needs the truth)'] = img[np.where(ok[None], n(truth) @ f.T, -1).argmax(1)]
    if j == 6:
        return
    jobs = [((v[i:340:12] >= 128).astype('f4'), (truth[i::12] >= 128).astype('f4')) for v in V.values() for i in (0, 4, 8)]
    with mp.get_context('spawn').Pool(5) as q:
        o = q.map(official, jobs, chunksize=1)
    for i, k in enumerate(V):
        s = np.concatenate(o[3 * i:3 * i + 3])
        print(f'{m} {j} {k}: OCF {s.mean():.2f} +- {s.std() / len(s)**.5:.2f} | {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
