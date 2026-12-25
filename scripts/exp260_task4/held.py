"""EXP260: official OCF of the kept-out characters (all 343, real responses) for one or several drawing networks and their average; also without the characters that have a similar practice image (near.py).
usage: held.py mouse tag1,tag2,... """
import multiprocessing as mp, sys
import numpy as np
from ocfdiff import official
T = '/tmp/siclink260/'


def main():
    m, tags = sys.argv[1], sys.argv[2].split(',')
    d = [np.load(T + f'd_{m}_6_{t}.npz') for t in tags]
    i = d[0]['held_ids']
    y = (np.load(T + 'pool.npz')['images'][i] >= 128).astype('f4')
    near = np.load(T + 'near_held.npy')
    x = {t: q['held'] for t, q in zip(tags, d)}
    if len(tags) > 1:
        x['average'] = sum(x.values()) / len(tags)
    jobs = [((np.round(v[a:a + 49] * 255) / 255).astype('f4'), y[a:a + 49]) for v in x.values() for a in range(0, len(y), 49)]
    with mp.get_context('spawn').Pool(4) as p:
        s = np.concatenate(p.map(official, jobs, chunksize=1)).reshape(len(x), -1)
    for n, v in zip(x, s):
        print(f'{m} {n}: all {v.mean():.2f} +- {v.std() / len(v)**.5:.2f}; without similar practice images (overlap below .7, {(near < .7).sum()}) {v[near < .7].mean():.2f}, with {v[near >= .7].mean():.2f}; spread 10% {np.quantile(v, .1):.0f}, 90% {np.quantile(v, .9):.0f}')


if __name__ == '__main__':
    main()
