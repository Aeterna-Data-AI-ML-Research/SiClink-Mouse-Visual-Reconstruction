"""EXP260: collect the predictions of characters by models that never saw them (job5.sh) -> oof_{mouse}.npz: ids (sorted), pred [n, units x steps]
usage: oof.py [prefix=p] [out=oof] [zero=0]     zero=1: with the check characters too (final models only), from e_{mouse}_6_{prefix}0.npz"""
import sys
import numpy as np
T = '/tmp/siclink260/'
arg = dict(a.split('=') for a in sys.argv[1:])
pre, out, zero = arg.get('prefix', 'p'), arg.get('out', 'oof'), int(arg.get('zero', 0))
for m in ('mice1', 'mice2'):
    i, p = [], []
    for k in range(0 if zero else 1, 8):
        e = np.load(T + f'e_{m}_6_{pre}{k}.npz')
        i.append(e['held'])
        p.append(e['pred'][e['held']])
    i, p = np.concatenate(i), np.concatenate(p)
    o = i.argsort()
    assert len(set(i)) == len(i)
    np.savez(T + f'{out}_{m}.npz', ids=i[o], pred=p[o])
    print(m, 'characters with honest predictions', len(i), 'check characters among them', len(np.intersect1d(i, np.random.default_rng(9).permutation(2748)[:343])))
