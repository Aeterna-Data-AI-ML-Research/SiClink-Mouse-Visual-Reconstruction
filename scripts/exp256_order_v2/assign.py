"""EXP258: decoder score + b * spike-prediction network, then the one-to-one matching over all unknown trials of a recording (Task 3 and hidden ones together).
The strength g of the whole and b are chosen on three recordings and judged on the fourth. Gaps outside a trial's list of 160 get the list's lowest score.
usage: assign.py mouse gaps tag[,tag2,...] [save=NAME] [fixed=g,b]
  save: writes ctx_NAME_*.npy and gaps_NAME_* with the average choice of g and b;  fixed: the real decode, no hidden trials, g and b taken from the rehearsal"""
import sys
import numpy as np
import torch
from nce import OUT
from passchain import G

m, gaps, tags = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
save = [q[5:] for q in sys.argv if q.startswith('save=')]
fixed = [tuple(map(float, q[6:].split(','))) for q in sys.argv if q.startswith('fixed=')]
torch.set_num_threads(3)
D = []
for j in range(1, 5):
    z = np.load(OUT / f'gaps_{gaps}_{m}_{j}.npz')
    n = len(z['gap'])
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:n - G])
    col = np.full(5 * G, -1)
    col[z['open']] = np.arange(len(z['open']))
    with np.errstate(all='ignore'):  # NaN: a network that was trained on this trial has no say about it
        ll = np.stack([np.load(OUT / f'argap_{t}_{m}.npz')[f'll{j}'].sum(2) for t in tags])
        say = ~np.isnan(ll)
        ll = (np.where(say, ll, 0).sum(0) / np.maximum(say.sum(0), 1)).astype('f4')
    assert len(ll) == n, 'the network has not scored all unknown trials'
    D.append(dict(old=torch.as_tensor(z['parts'].astype('f4') @ z['w'].astype('f4')), ll=torch.as_tensor(ll - ll.mean(1, keepdims=True)), c=torch.as_tensor(col[z['gap'].astype(int)]),
                  open=torch.as_tensor(z['open'].astype(int)), cap=torch.as_tensor(z['cap']), hid=torch.as_tensor(h), gap=z['gap'].astype(int)))


def match(d, g, b, it=40):
    s = g * (d['old'] + b * d['ll'])
    S = s.amin(1, keepdim=True).expand(-1, len(d['open'])).clone() - 1
    S.scatter_(1, d['c'], s)
    v, lc = torch.zeros(S.shape[1]), torch.log(d['cap'].clamp_min(1e-6))
    for _ in range(it):
        u = -torch.logsumexp(S + v, 1)
        v = torch.minimum(lc - torch.logsumexp(S + u[:, None], 0), torch.full_like(v, 30.))
    R = (S + u[:, None] + v).exp()
    return R / R.sum(1, keepdim=True)


def judge(R, d):
    C = torch.zeros(len(R), G).index_add_(1, d['open'] % G, R)[G:]
    i = torch.arange(len(C))
    return (C.argmax(1) == d['hid']).numpy(), torch.log2(C[i, d['hid']] + 1e-9).numpy() + np.log2(G)


def write(name, g, b):
    top = []
    for d, j in zip(D, range(1, 5)):
        R = match(d, g, b)
        C = torch.zeros(len(R), G).index_add_(1, d['open'] % G, R)
        np.save(OUT / f'ctx_{name}_{m}_{j}.npy', C.half().numpy())
        v, i = R.topk(160, 1)
        np.savez(OUT / f'gaps_{name}_{m}_{j}.npz', gap=d['open'][i].numpy().astype('i2'), p=v.numpy())
        top.append(round(float(C[:G].amax(1).mean()), 3))
    print('saved', name, f'strength {g:.2f}, network {b:.3f}, Task 3 certainty {top}')


if __name__ == '__main__':
    if fixed:
        assert save and all(len(d['old']) == G for d in D)
        write(save[0], *fixed[0])
        sys.exit()
    gs, bs = (1., 1.2), (0., .1, .15, .2, .3)
    A = {(g, b): [judge(match(d, g, b), d) for d in D] for b in bs for g in gs}
    old, new, bits, ch = [], [], [], []
    for j in range(4):
        rest = [i for i in range(4) if i != j]
        best = lambda ks: max(ks, key=lambda k: np.mean([A[k][i][1].mean() for i in rest]))
        k0, k1 = best([k for k in A if k[1] == 0]), best(A)
        ch.append(k1)
        old.append(A[k0][j][0]), new.append(A[k1][j][0]), bits.append([A[k0][j][1].mean(), A[k1][j][1].mean()])
    a, b = np.concatenate(old).astype(float), np.concatenate(new).astype(float)
    d_ = b - a
    print(f'{m} {",".join(tags)} with matching: right {a.mean():.4f} -> {b.mean():.4f} {np.round([q.mean() for q in new], 3)}, difference {d_.mean():+.4f} +- {d_.std() / len(d_)**.5:.4f}; bits {np.mean(bits, 0).round(3)}; chosen (strength, network) {ch}')
    if save:
        write(save[0], *np.mean(ch, 0))
