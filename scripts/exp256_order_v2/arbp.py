"""EXP259: decoder + spike-prediction networks (assign.py) + messages between neighbouring open gaps (arpair.py), then the one-to-one matching. Repeated a few times.

Message to trial t_b in gap b: log of the average of exp(c * log likelihood given t_a) over the belief in t_a (without what b itself told a), minus what the network score used so far.
Weights (g strength, b network, c message) are chosen on three recordings, judged on the fourth. Control: the pair scores of every gap pair are scrambled between the neighbour's candidates.
usage: arbp.py mouse gaps tags pairtags belief [save=NAME] [fixed=g,b,c] [control=1] [it=3]"""
import sys
import numpy as np
import torch
from nce import OUT
from passchain import G
sys.argv, ARG = [sys.argv[0], sys.argv[1], sys.argv[2], sys.argv[3]], sys.argv
import assign
from assign import D, match, judge, m
pt, belief = ARG[4].split(','), ARG[5]
opt = dict(q.split('=') for q in ARG[6:])
IT = int(opt.get('it', 3))
X = []
for j, d in zip(range(1, 5), D):
    Z = [np.load(OUT / f'arpair_{t}_{m}.npz') for t in pt]
    z = Z[0]
    n = len(d['gap'])
    row = np.full(5 * G + 10, -1)
    row[4 * G:5 * G] = np.arange(G)
    row[4 * d['hid'].numpy() + 3] = G + np.arange(len(d['hid']))
    av = lambda k: np.mean([q[f'{k}{j}'] for q in Z], 0).astype('f8')
    e = {k: av(k) for k in ('bga', 'agb', 'bn', 'bu', 'an', 'au')}
    if 'control' in opt:
        rng = np.random.default_rng(0)
        for k, ax in (('bga', 1), ('agb', 2)):
            r = rng.random((e[k].shape[0], e[k].shape[ax])).argsort(1)
            e[k] = np.take_along_axis(e[k], r[:, :, None] if ax == 1 else r[:, None], ax)
    # where the list of 160 gaps of a trial holds this gap
    at = np.full((n, 5 * G), -1, 'i2')
    at[np.arange(n)[:, None], d['gap']] = np.arange(d['gap'].shape[1])
    ra, rb = row[z[f'ta{j}']], row[z[f'tb{j}']]
    ia, ib = at[ra, z[f'a{j}'][:, None]], at[rb, z[f'b{j}'][:, None]]
    col = np.full(5 * G, -1)
    col[d['open'].numpy()] = np.arange(len(d['open']))
    X.append(dict(e=e, ra=ra, rb=rb, ia=ia, ib=ib, ca=col[z[f'a{j}']], cb=col[z[f'b{j}']]))
lse = lambda x, ax: np.logaddexp.reduce(x, ax)


def solve(d, x, g, b, c):
    ll0 = d['ll']
    R = match(d, g, b)
    if not c:
        return R
    e = x['e']
    n = len(ll0)
    ma = mb = 0.                                    # messages in units of the final score
    same = x['ra'][:, :, None] == x['rb'][:, None]
    for it in range(IT):
        Rn = R.numpy()
        pa, pb = Rn[x['ra'], x['ca'][:, None]], Rn[x['rb'], x['cb'][:, None]]
        cav = lambda p, q: (lambda w: w / np.maximum(w.sum(1, keepdims=True) + np.maximum(1 - p.sum(1, keepdims=True), .02), 1e-9))(p * np.exp(-np.clip(q, -8, 8)))
        qa, qb = cav(pa, ma), cav(pb, mb)
        ra, rb = np.maximum(1 - qa.sum(1), .02), np.maximum(1 - qb.sum(1), .02)
        A = np.where(same, -60., c * e['bga'] + np.log(qa + 1e-9)[:, :, None])
        nb = np.logaddexp(lse(A, 1), np.log(rb * 0 + ra)[:, None] + c * e['bn']) - c * e['bu']
        B = np.where(same, -60., c * e['agb'] + np.log(qb + 1e-9)[:, None])
        na = np.logaddexp(lse(B, 2), np.log(rb)[:, None] + c * e['an']) - c * e['au']
        # both networks and both directions describe the same pair, so each side takes its own estimate only
        ma, mb = (.5 * ma + .5 * na, .5 * mb + .5 * nb) if it else (na, nb)
        add = torch.zeros_like(ll0)
        for r_, i_, v in ((x['ra'], x['ia'], ma), (x['rb'], x['ib'], mb)):
            ok = i_ >= 0
            add.index_put_((torch.as_tensor(r_[ok]), torch.as_tensor(i_[ok].astype(int))), torch.as_tensor(v[ok].astype('f4')), accumulate=True)
        d2 = dict(d)
        d2['old'] = d['old'] + add / g
        R = match(d2, g, b)
    return R


if __name__ == '__main__':
    if 'fixed' in opt:
        g, b, c = map(float, opt['fixed'].split(','))
        R = [solve(d, x, g, b, c) for d, x in zip(D, X)]
    else:
        g0, b0 = (float(q) for q in opt.get('start', '1.05,.2').split(','))
        A = {}
        for b in sorted({round(b0 * f, 3) for f in (.75, 1., 1.3)}):
            for c in (0., .1, .2, .3, .45):
                A[g0, b, c] = [judge(solve(d, x, g0, b, c), d) for d, x in zip(D, X)]
        old, new, bits, ch = [], [], [], []
        for j in range(4):
            rest = [i for i in range(4) if i != j]
            best = lambda ks: max(ks, key=lambda k: np.mean([A[k][i][1].mean() for i in rest]))
            k0, k1 = best([k for k in A if k[2] == 0]), best(A)
            ch.append(k1)
            old.append(A[k0][j][0]), new.append(A[k1][j][0]), bits.append([A[k0][j][1].mean(), A[k1][j][1].mean()])
        a, b = np.concatenate(old).astype(float), np.concatenate(new).astype(float)
        q = b - a
        print(f'{m} pairs {",".join(pt)}{" CONTROL" if "control" in opt else ""}: right {a.mean():.4f} -> {b.mean():.4f}, difference {q.mean():+.4f} +- {q.std() / len(q)**.5:.4f}; bits {np.mean(bits, 0).round(3)}; chosen {ch}', flush=True)
        g, b, c = np.mean(ch, 0)
        R = [solve(d, x, g, b, c) for d, x in zip(D, X)] if 'save' in opt else None
    if 'save' in opt:
        for d, r, j in zip(D, R, range(1, 5)):
            C = torch.zeros(len(r), G).index_add_(1, d['open'] % G, r)
            np.save(OUT / f"ctx_{opt['save']}_{m}_{j}.npy", C.half().numpy())
            v, i = r.topk(160, 1)
            np.savez(OUT / f"gaps_{opt['save']}_{m}_{j}.npz", gap=d['open'][i].numpy().astype('i2'), p=v.numpy())
        print('saved', opt['save'], f'weights {g:.2f} {b:.3f} {c:.3f}')
