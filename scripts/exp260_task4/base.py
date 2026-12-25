"""EXP260, rehearsal of Task 4 on Task 1: draw a character that was never seen, from 20 repeats of ONE recording, without a list of candidates.
Training: the 2,748 characters of that recording (4 repeats each; session 6 has 5). Test: the 340 Task 1 characters (names from runs/exp257_t1_clean/t1_order.npz).
Method: ridge regression from the average response (sqrt counts, 25 ms steps) to the 64 x 64 image, then a contrast curve. Nothing here uses the test images except the score.
usage: base.py mouse recording"""
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / 'scripts/exp252_neuroclip_t3')]
DATA = Path('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset')
B = 10


def load(p, U):
    z = np.load(p)
    n = len(z['trial_ptr']) - 1
    tr = np.repeat(np.arange(n), np.diff(z['trial_ptr']))
    b = np.minimum(z['spike_samples'] // (7500 // B), B - 1)
    X = np.bincount((tr * U + z['unit_index']) * B + b, minlength=n * U * B).reshape(n, U * B)
    return np.sqrt(X).astype('f4'), z


def main():
    from score_actions import cpu_images
    m, j = sys.argv[1], int(sys.argv[2])
    U, t0 = {'mice1': 134, 'mice2': 78}[m], time.time()
    pics = np.load(DATA / 'train/pictures.npz')['images'].astype('f4') / 255
    X, z = load(DATA / f'train/{m}/session{j}.npz', U)
    n = np.bincount(z['target'], minlength=2748)
    A = np.zeros((2748, X.shape[1]))
    np.add.at(A, z['target'], X)
    A /= n[:, None]
    Q, q = load(DATA / f'test/task1/{m}/session{j}.npz', U)
    Q = Q.reshape(340, 20, -1).mean(1).astype('f8')
    t1 = np.load(R / 'runs/exp257_t1_clean/t1_order.npz')
    truth = (t1['images'][t1['top'][(0 if m == 'mice1' else 4) + j - 1]] >= 128).astype('f4')
    mu, sd = A.mean(0), X.std(0).clip(.05)
    A, Q = (A - mu) / sd, (Q - mu) / sd
    Y0 = pics.reshape(2748, -1)
    Y = Y0 - Y0.mean(0)
    K, k = A @ A.T, Q @ A.T
    P = {}
    for lam in (300., 1000., 3000.):
        P[lam] = Y0.mean(0) + k @ np.linalg.solve(K + lam * np.eye(2748), Y)
        c = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(P[lam] - Y0.mean(0), truth.reshape(340, -1) - Y0.mean(0))])
        print(f'{m} {j} ridge {lam:.0f}: correlation of drawn and true image, average image removed: {c:.3f}')
    V = {}
    for lam in P:
        p = P[lam]
        for ink in (.15, .22, .3):  # the brightest share of the pixels becomes ink
            th = np.quantile(p, 1 - ink, axis=1)[:, None]
            V[f'ridge {lam:.0f}, ink {ink}'] = 1 / (1 + np.exp(-(p - th) / .06))
    V['average character'] = np.repeat(Y0.mean(0)[None], 340, 0)
    near = ((P[1000.] - P[1000.].mean(1, keepdims=True)) @ ((Y0 - Y0.mean(1, keepdims=True)) / np.linalg.norm(Y0 - Y0.mean(1, keepdims=True), axis=1)[:, None]).T).argmax(1)
    V['most similar training character'] = (Y0[near] >= .5).astype('f4')
    sub = np.arange(0, 340, 3)
    jobs = [(v.reshape(-1, 64, 64)[sub[i::3]].astype('f4'), truth[sub[i::3]]) for v in V.values() for i in range(3)]
    with mp.get_context('spawn').Pool(6) as p:
        o = p.map(cpu_images, jobs, chunksize=1)
    for i, n_ in enumerate(V):
        s = np.concatenate(o[3 * i:3 * i + 3])
        print(f'{m} {j} {n_:32s} OCF {s.mean():.2f} +- {s.std() / len(s)**.5:.2f} | {time.time() - t0:.0f}s')
    np.savez_compressed(R / f'runs/exp260_task4/base_{m}_{j}.npz', P=P[1000.].reshape(-1, 64, 64).astype('f4'), truth=truth.astype('u1'))


if __name__ == '__main__':
    main()
