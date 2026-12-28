"""EXP262: many more simple signs: random strokes (pool.py strokes, new seeds) and composed signs (fampool3.py). No test recording is read.
writes /tmp/siclink260/bigpool.npz: images (first the 2,748 training characters), fam (0 strokes, 1 to 4 composed), names      usage: bigpool.py strokes composed [cores=16]      needs fam3parts.npz (fampool3.py parts) on a rented machine"""
import sys
import time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
T = Path('/tmp/siclink260')


def work(job):
    if job[0] == 'random strokes':
        from pool import strokes
        return job[0], strokes(job[1])
    import fampool3
    return fampool3.make(job)


if __name__ == '__main__':
    import fampool3
    t0, a, b = time.time(), int(sys.argv[1]), int(sys.argv[2])
    cores = int(dict(x.split('=') for x in sys.argv[3:]).get('cores', 16))
    L = list(fampool3.LAYOUT)
    jobs = [('random strokes', 500000 + i) for i in range(a // 250)] + [(k, 900000 + 10000 * i + j, 250) for i, k in enumerate(L) for j in range(b // 4 // 250)]
    with get_context('fork').Pool(cores) as p:
        r = p.map(work, jobs, chunksize=4)
    N = ['random strokes'] + L
    im = [np.load(T / 'pool.npz')['images'][:2748]] + [x for _, x in r]
    fam = [np.full(2748, -1)] + [np.full(len(x), N.index(k)) for k, x in r]
    np.savez(T / 'bigpool.npz', images=np.concatenate(im), fam=np.concatenate(fam), names=np.array(N))
    print(f'{sum(map(len, im)) - 2748} images, ink {np.mean([(x[::25] >= 128).mean() for x in im[1:]]):.3f} | {time.time() - t0:.0f}s')
