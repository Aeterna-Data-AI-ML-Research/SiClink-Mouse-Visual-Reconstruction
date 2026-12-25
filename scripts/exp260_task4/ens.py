"""EXP260: average the response predictions of several models (same whitening, same characters kept out) and print the share explained on those characters.
usage: ens.py mouse out_tag tag1,tag2,...      reads e_{mouse}_6{tag}.npz, writes e_{mouse}_6{out_tag}.npz"""
import sys
from pathlib import Path
import numpy as np
T = Path('/tmp/siclink260')
m, out, tags = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
y = np.load(T / f'f_{m}_6.npz')['tr'].astype('f4')
K, p, W, te, one = y.shape[1], 0, None, None, []


def share(q):
    a = y.mean(1) @ W
    n = (((y[te] - y[te].mean(1, keepdims=True)) @ W)**2).sum() / (K - 1) / K
    tr = np.setdiff1d(np.arange(len(y)), te)
    return 1 - (((a[te] - q[te] @ W)**2).sum() - n) / (((a[te] - a[tr].mean(0))**2).sum() - n)


for t in tags:
    e = np.load(T / f'e_{m}_6{t}.npz')
    if W is None:
        W, te = e['W'], e['held']
    assert (te == e['held']).all() and np.allclose(W, e['W'], atol=1e-4)
    q = e['pred'].astype('f4')
    one.append(share(q))
    p = p + q / len(tags)
print(f'{m} {out}: single models {np.round(one, 3)}, average of {len(tags)}: {share(p):.3f}', flush=True)
np.savez(T / f'e_{m}_6{out}.npz', pred=p.astype('f2'), held=te, W=W)
