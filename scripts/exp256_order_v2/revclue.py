"""EXP265: the reverse question. The networks score a trial at a place given the known trials around it. Here: if this trial sat at the place, are the spikes of the KNOWN trials around it better predicted? No training, networks of arnet4b.py as they are.
For a trial t and a listed place p, and the three places q that see p as (0) the one before them, (1) the one after them, (2) the one before the one before them:
   log P(known trial at q | t sits at p) - log mean over `ref` random unknown trials of the same                       0 when q has no known trial
Hidden rehearsal trials are unknown everywhere. Neighbours filled in from a decode are used at q's OTHER sides only.
usage: revclue.py mouse decode chain net out gaps=NAME prom=NAME [rows=hid|all] [ref=24] [rev=1] [h=512 p=.35] [hide=.2] [s5=]        writes clue{out}_{gaps}_{decode}_{mouse}_{j}.npy [trial, 160, 3]"""
import math
import sys
import time
import numpy as np
import torch
from arnet import B
from arnet4b import AR2, SHAPE, Front, Mouse, Trunk, fit
from nce import OUT, dev
from passchain import G
m, name, chain, src, out = sys.argv[1:6]
opt = dict(hide=.2, h=320, p=.25, e=96, rev=0, s5=None, promote=0, prom='', query=0, qfile='', qthr=.8, img=1, fill=.25, gaps='p2', rows='hid', ref=24, bs=6000); opt.update(q.split('=') for q in sys.argv[6:])
t0 = time.time(); torch.manual_seed(0); V = torch.zeros(G, SHAPE, device=dev); mo = Mouse(m, name, chain, opt, V)
net = AR2(Front(mo.U, int(opt['h']), 96, float(opt['p']), 0, 1), Trunk(int(opt['h']), 96, float(opt['p']))).to(dev); net.load_state_dict(torch.load(OUT / f'arnet4_{src}_{m}.pt', map_location=dev)); net.eval()
prv, nxt = mo.Wn                                                            # in the direction the network reads
SLOT = [nxt[1], prv[1], nxt[2]]                                             # place -> the place that sees it as: one before / one after / two before


@torch.no_grad()
def score(x, C, iq, own, t, slot):
    """log likelihood of the known trials own at the cached places iq when trial t sits in the given slot"""
    r = []
    for a in torch.arange(len(iq), device=dev).split(int(opt['bs'])):
        L, R, sl, T, Q, fl, vg, vp = (c[iq[a]].float() for c in C); z = x.Z[t[a]].float()
        if slot == 0: L[:, B:] = z; fl[:, 0] = 1
        elif slot == 1: R = z; fl[:, 2] = 1
        else: L[:, :B] = z * fl[:, 0, None, None]; fl[:, 1] = fl[:, 0]
        o = own[iq[a]]; r.append(fit(x, o, net(net.gap(L, R, sl, T, Q, fl, vg, vp), x.Z[o].float())).sum(1))
    return torch.cat(r)


for x in mo.X[:4]:
    j = x.j; gap = np.load(OUT / f"gaps_{opt['gaps']}_{m}_{j}.npz")['gap'].astype(int); un = np.r_[4 * G + np.arange(G), 4 * mo.hid[j] + 3].astype(int); n0 = G if opt['rows'] == 'hid' else 0
    gp, rows = torch.as_tensor(gap[n0:], device=dev), torch.as_tensor(un[n0:], device=dev); pool = torch.as_tensor(un, device=dev); res = np.zeros(gp.shape + (3,), 'f4')
    for s, to in enumerate(SLOT):
        q = to[gp]; kn = (q >= 0) & (x.at0[q.clamp_min(0)] >= 0); uq, inv = torch.unique(q[kn], return_inverse=True); own = x.at0[uq]
        with torch.no_grad(): C = [torch.cat(c).half() for c in zip(*[mo.conditions(x, a, b) for a, b in zip(uq.split(1024), own.split(1024))])]
        t = rows[:, None].expand_as(gp)[kn]; ll = score(x, C, inv, own, t, s)
        k = int(opt['ref']); f = score(x, C, torch.arange(len(uq), device=dev).repeat_interleave(k), own, pool[torch.randint(len(pool), (len(uq) * k,), device=dev)], s).view(-1, k); f = torch.logsumexp(f, 1) - math.log(k)
        v = torch.zeros(gp.shape, device=dev); v[kn] = ll - f[inv]; res[:, :, s] = v.cpu().numpy()
    np.save(OUT / f"clue{out}_{opt['gaps']}_{name}_{m}_{j}.npy", res); msg = ''
    if float(opt['hide']):
        h = gap[G:] % G == mo.hid[j][:, None]; r = res[-len(h):]; ok = h.any(1); msg = ' | right place minus the other listed places, nats: ' + ' '.join(f'{(r[:, :, s][h].mean() - r[:, :, s][~h & ok[:, None]].mean()):+.2f} (spread {r[:, :, s][~h].std():.2f})' for s in range(3))
    print(f'{m} recording {j}, {src}: {res.shape[0]} trials{msg} | {time.time() - t0:.0f}s', flush=True)
