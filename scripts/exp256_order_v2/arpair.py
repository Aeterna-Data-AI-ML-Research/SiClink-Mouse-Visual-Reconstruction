"""EXP259: two neighbouring gaps that are BOTH open. The networks so far see an unknown neighbour as "unknown" (or filled in when the decoder is fairly sure). Here every likely pair is scored:
log likelihood of trial t_b in gap b when t_a sits just before it, and of t_a in gap a when t_b sits just after it, for the K likeliest trials of both gaps.

usage: arpair.py mouse decode chain tag[,tag2,...] belief=NAME [gaps=reh hide=.2 s5=SUFFIX K=12]      networks of arnet2.py or arnet3.py (tag, with :rev for backward ones, :shape, :t1, in any combination)
writes arpair_{tag}_{mouse}.npz per network: for recording j  a{j}, b{j} [n] positions, ta{j}, tb{j}, pa{j}, pb{j} [n, K] trials and their belief,
bga{j}, agb{j} [n, Ka, Kb] log likelihoods of b's trial given a's and the reverse, bn{j}, bu{j}, an{j}, au{j} [n, K] the same without neighbour and as used by arnet2.py"""
import sys
import time
import numpy as np
import torch
from nce import OUT, dev
from passchain import G, P
from arnet3 import Mouse, AR2, Front, Trunk, fit, shapes, SHAPE  # equal to arnet2.py without t1=1
from arnet import B

m, name, chain, tags = sys.argv[1:5]
arg = dict(q.split('=') for q in sys.argv[5:])
K = int(arg.get('K', 12))
t0 = time.time()


def chunks(n, k):
    return torch.arange(n, device=dev).split(k)


@torch.no_grad()
def score(net, mo, x, pos, slot, sit, tr):
    """pos [n] gaps, sit [n, K] trials put into the neighbour slot (0 previous, 2 next; None: leave as it is, -1: empty), tr [n, K2] judged trials -> [n, K, K2]"""
    n, Ks = len(pos), 1 if sit is None else sit.shape[1]
    out = torch.zeros(n, Ks, tr.shape[1])
    for c in chunks(n * Ks, 768):
        i, k = c // Ks, c % Ks
        L, R, sl, T, Q, fl, vg, vp = mo.conditions(x, pos[i])
        if sit is not None:
            s = sit[i, k]
            v = x.Z[s.clamp_min(0)].float() * (s >= 0)[:, None, None]
            fl = fl.clone()
            fl[:, slot] = (s >= 0).float()
            if slot == 0:
                L = torch.cat([L[:, :B], v], 1)
            else:
                R = v
        g = net.gap(L, R, sl, T, Q, fl, vg, vp)
        e = torch.arange(len(c), device=dev).repeat_interleave(tr.shape[1])
        t = tr[i].reshape(-1)
        ll = torch.cat([fit(x, t[q], net({a: b[e[q]] for a, b in g.items()}, x.Z[t[q]].float())).sum(1) for q in chunks(len(t), 5000)])
        out.view(n * Ks, -1)[c.cpu()] = ll.reshape(len(c), -1).cpu()
    return out


cache = {}
for tag_ in tags.split(','):
    tag, *kind = tag_.split(':')
    rev, sh, t1 = int('rev' in kind), int('shape' in kind), int('t1' in kind)
    opt = dict(hide=float(arg.get('hide', .2)), gaps=arg.get('gaps', 'reh'), fill=.5, rev=rev, s5=arg.get('s5'), prom=arg['belief'], promote=0, query=0, qfile='', qthr=.8, t1=t1)
    z = torch.load(next(q for q in (OUT / f'arnet3_{tag}_{m}.pt', OUT / f'arnet2_{tag}_{m}.pt') if q.exists()), map_location='cpu')
    h, e = z['f.out.weight'].shape[1], z['f.iX.weight'].shape[0]
    if (rev, sh, t1) not in cache:
        cache.clear()
        cache = {(rev, sh, t1): Mouse(m, name, chain, opt, shapes() if sh else torch.zeros(G, SHAPE, device=dev))}      # one at a time, memory
    mo = cache[rev, sh, t1]
    net = AR2(Front(mo.U, h, e, 0., sh), Trunk(h, e, 0.)).to(dev)
    net.load_state_dict(z)
    net.eval()
    out = {}
    for x in mo.X[:4]:
        j = x.j
        f = np.load(OUT / f"gaps_{arg['belief']}_{m}_{j}.npz")
        rows = np.r_[4 * G + np.arange(G), 4 * mo.hid[j] + 3].astype(int)
        gap, p = f['gap'].astype(int), f['p'].astype('f4')
        order = np.lexsort((-p.reshape(-1), gap.reshape(-1)))                # by gap, the likeliest trial first
        gs, ps, ts = gap.reshape(-1)[order], p.reshape(-1)[order], np.repeat(rows, gap.shape[1])[order]
        first = np.searchsorted(gs, np.arange(P * G))
        n_ = np.searchsorted(gs, np.arange(P * G), side='right') - first
        CT, CP = np.full((P * G, K), -1), np.zeros((P * G, K), 'f4')
        for k in range(K):
            ok = n_ > k
            CT[ok, k], CP[ok, k] = ts[first[ok] + k], ps[first[ok] + k]
        prev = mo.W[0][1].cpu().numpy()
        op = x.at0.cpu().numpy() < 0
        b = np.where(op & (prev >= 0) & op[np.maximum(prev, 0)] & (n_ >= K))[0]
        b = b[n_[prev[b]] >= K]
        a = prev[b]
        A, B_, ta, tb = (torch.as_tensor(q, device=dev) for q in (a, b, CT[a], CT[b]))
        none = torch.full((len(b), 1), -1, device=dev)
        sa, sb = (2, 0) if not rev else (0, 2)                                    # slot of the later neighbour when judging a, of the earlier one when judging b
        r = {}
        r['bga'] = score(net, mo, x, B_, sb, ta, tb)
        r['bn'], r['bu'] = score(net, mo, x, B_, sb, none, tb)[:, 0], score(net, mo, x, B_, sb, None, tb)[:, 0]
        r['agb'] = score(net, mo, x, A, sa, tb, ta).transpose(1, 2)
        r['an'], r['au'] = score(net, mo, x, A, sa, none, ta)[:, 0], score(net, mo, x, A, sa, None, ta)[:, 0]
        out.update({f'{k}{j}': v.numpy().astype('f4') for k, v in r.items()})
        out.update({f'a{j}': a, f'b{j}': b, f'ta{j}': CT[a], f'tb{j}': CT[b], f'pa{j}': CP[a], f'pb{j}': CP[b]})
        print(f'{m}_{j} {tag}: {len(b)} neighbouring pairs of open gaps, {time.time()-t0:.0f}s', flush=True)
    np.savez(OUT / f'arpair_{tag}_{m}.npz', **out)
