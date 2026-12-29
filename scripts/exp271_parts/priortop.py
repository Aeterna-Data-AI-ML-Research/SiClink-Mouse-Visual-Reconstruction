"""EXP271, Dec 29: a pair pool picked by the learned shares ALONE: the N pairs of font-cut halves with the highest prior under the shares of each mouse (partem_real_*.npz), whatever any single recording says.
Why: the per-shape lists of mkpool.py are the sum rule's best pairs; the networks are the better judge, so every LIKELY pair should be put before them (100,000 pairs hold half of the prior of all 11.4 million).
Writes /tmp/siclink260/poolpt.npz (the pictures that are not in the base pool yet; the 2,748 training pictures first, as every pool) and, once its predictions e_<mouse>_6_pt.npz exist (join=1), the joined pool
/tmp/siclink260/poolpx.npz with e_<mouse>_6_px.npz (base pool followed by the new pictures).      usage: priortop.py [n=100000] [base=poolpp:pp] [join=1 [out=px]]      (join with base=poolck:ck out=cx: the same for the check characters; a few pictures may then be there twice)"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
arg = dict(n='100000', base='poolpp:pp', join='0', out='px'); arg.update(a.split('=') for a in sys.argv[1:])
n, (base, btag), D = int(arg['n']), arg['base'].split(':'), Path('/tmp/siclink260')
if arg['join'] == '1':
    zb, zt = np.load(D / f'{base}.npz'), np.load(D / 'poolpt.npz')
    img = np.concatenate([zb['images'], zt['images'][2748:]]); a, b = np.r_[zb['a'], zt['a']], np.r_[zb['b'], zt['b']]
    np.savez(D / f'pool{arg["out"]}.npz', images=img, code=np.arange(len(img)), a=a, b=b); del img
    for m in ('mice1', 'mice2'):
        eb, et = np.load(D / f'e_{m}_6_{btag}.npz'), np.load(D / f'e_{m}_6_pt.npz')
        dev = float(np.abs(eb['pred'][:2748].astype('f4') - et['pred'][:2748].astype('f4')).max()); assert dev < 1e-2 and np.array_equal(eb['held'], et['held']), dev
        pred = np.concatenate([eb['pred'], et['pred'][2748:]]); assert len(pred) == 2748 + len(a)
        np.savez(D / f'e_{m}_6_{arg["out"]}.npz', pred=pred, held=eb['held'], W=eb['W']); print(m, pred.shape, 'largest difference on the shared rows', dev)
    sys.exit()
side = np.load(R / 'runs/exp262/cloud17/hv_index.npz')['side']; NC = [(np.flatnonzero(side == 2 * q), np.flatnonzero(side == 2 * q + 1)) for q in (0, 1)]; n0 = len(NC[0][0]) * len(NC[0][1])
pa, pb = [], []
for m in ('mice1', 'mice2'):
    z = np.load(f'/tmp/siclink262/partem_real_{m}.npz')
    v = np.concatenate([(z['rho'][q] + z[f'a{q}'][:, None] + z[f'b{q}'][None, :]).ravel() for q in (0, 1)]).astype('f4')
    ix = np.argpartition(-v, n)[:n]; print(f'{m}: the {n} highest-prior pairs hold {np.exp(v[ix].astype("f8")).sum():.3f} of the prior; {np.mean(ix < n0):.0%} of them beside')
    for q in (0, 1):
        loc = ix[(ix >= n0) == bool(q)] - q * n0; pa.append(NC[q][0][loc // len(NC[q][1])]); pb.append(NC[q][1][loc % len(NC[q][1])])
pairs = np.unique(np.stack([np.concatenate(pa), np.concatenate(pb)], 1), axis=0)
H = np.load('/tmp/siclink262/up_e/hv_0.npz')['images']; known, H = H[:2748], H[2748:2748 + 9511]; assert len(H) == len(side)
rng = np.random.default_rng(1); w1, w2 = rng.integers(1, 2**31, 4096).astype('u8'), rng.integers(1, 2**31, 4096).astype('u8')
key = lambda x: (x.reshape(len(x), -1).astype('u8') @ w1) ^ ((x.reshape(len(x), -1).astype('u8') @ w2) << np.uint64(20))       # a picture's fingerprint (two sums with random weights)
zb = np.load(D / f'{base}.npz'); seen = set(np.concatenate([key(zb['images'][i:i + 20000]) for i in range(0, len(zb['images']), 20000)]).tolist()); del zb
keep, out = [], []
for i in range(0, len(pairs), 20000):
    x = np.maximum(H[pairs[i:i + 20000, 0]], H[pairs[i:i + 20000, 1]]); k = key(x)
    new = np.array([h not in seen and not seen.add(h) for h in k.tolist()]); keep.append(i + np.flatnonzero(new)); out.append(x[new])
keep, img = np.concatenate(keep), np.concatenate(out)
np.savez(D / 'poolpt.npz', images=np.concatenate([known, img]), code=np.arange(2748 + len(img)), a=pairs[keep, 0], b=pairs[keep, 1])
print(f'poolpt: {len(pairs)} likely pairs of both mice, {len(img)} pictures that are not in {base} yet; ink {np.mean(img >= 128):.3f}')
