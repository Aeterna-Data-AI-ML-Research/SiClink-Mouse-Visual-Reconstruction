"""EXP262: more composed signs (fampool3.py, new seeds), drawn like the hosts' pictures (normalise.py), joined to a set. No test recording is read.
  moresigns.py make 480000 [first=2000000]            writes moreraw.npz: the 2,748 training characters, then beside / above / three parts (3 : 3 : 2), fam 1 to 3
  moresigns.py join poolxbn _XBN moren _more poolxc _XC weights    adds them as kinds 41 to 43; every sort keeps its total weight, spread evenly; prints the weights"""
import sys
import time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
T, N, t0 = Path('/tmp/siclink260'), 2748, time.time()


def work(job):
    import fampool3
    return fampool3.make(job)


if __name__ == '__main__' and sys.argv[1] == 'make':
    import fampool3
    n, first = int(sys.argv[2]), int(dict(a.split('=') for a in sys.argv[3:]).get('first', 2000000))
    jobs = [(k, first + 100000 * i + j, 250) for i, (k, s) in enumerate(zip(list(fampool3.LAYOUT)[:3], (3, 3, 2))) for j in range(n * s // 8 // 250)]
    with get_context('fork').Pool(28) as p:
        r = p.map(work, jobs, chunksize=4)
    L = list(fampool3.LAYOUT)
    np.savez(T / 'moreraw.npz', images=np.concatenate([np.load(T / 'poolxv.npz')['images'][:N]] + [x for _, x in r]), fam=np.concatenate([np.full(N, -1)] + [np.full(len(x), 1 + L.index(k)) for k, x in r]))
    print(f'{sum(len(x) for _, x in r)} signs | {time.time() - t0:.0f}s')
elif __name__ == '__main__':
    a, ea, b, eb, out, eo = sys.argv[2:8]
    w = np.array([float(x) for x in sys.argv[8].split(',')])
    p, z = np.load(T / f'{a}.npz'), np.load(T / f'{b}.npz')
    k0 = p['kind']
    kind = np.concatenate([k0, (40 + z['fam'][N:]).astype(k0.dtype)])
    np.savez(T / f'{out}.npz', images=np.concatenate([p['images'], z['images'][N:]]), kind=kind, names=p['names'])
    for m in ('mice1', 'mice2'):
        x, y = np.load(T / f'e_{m}_6{ea}.npz'), np.load(T / f'e_{m}_6{eb}.npz')
        P, Y = x['pred'], y['pred']
        assert np.abs(P[:N].astype('f4') - Y[:N].astype('f4')).max() < .05, 'not the same models'
        np.savez(T / f'e_{m}_6{eo}.npz', pred=np.concatenate([P, Y[N:]]), held=x['held'], W=x['W'])
    n0, n1 = np.bincount(k0, minlength=45), np.bincount(kind, minlength=45)
    w = w * n0 / np.maximum(n1, 1)
    print(','.join(f'{x:.5f}'.rstrip('0').rstrip('.') for x in w))
