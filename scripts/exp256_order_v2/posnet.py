"""EXP256: a network trained to match a trial to its position (used by ctxdec4.py).

score(trial, position) = known parts (linear model, neighbour networks; learned weights) + low-rank product of a trial encoder and a position encoder.
Position input: both side contexts and the character block of ctxdec3 (the judged trial is left out of its character's means). Trained on known trials only,
four networks, each without one quarter of the characters; those quarters give the honest weights for the final combination."""
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from nce import dev


class Enc(nn.Module):
    """per-unit input [batch, U, n] and extra input -> d numbers from a linear + small network, U * q numbers from per-unit maps"""

    def __init__(s, U, n, extra, d, h, p, q):
        super().__init__()
        s.U, s.n = U, n
        k = U * n + extra
        s.lin = nn.Linear(k, d, bias=False)
        s.net = nn.Sequential(nn.Dropout(p), nn.Linear(k, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, d))
        s.unit = nn.Parameter(torch.randn(U, n, q) * .2)
        s.dr = nn.Dropout(p)
        nn.init.normal_(s.lin.weight, std=.01)

    def forward(s, x):
        y = s.dr(x)
        u = y[:, :s.U * s.n].reshape(len(x), s.n, s.U)
        return torch.cat([s.lin(y) + s.net(x), torch.einsum('bnu,unj->buj', u, s.unit).flatten(1)], 1)


class PosNet(nn.Module):
    def __init__(s, U, nt, np_, extra, w0, d=96, h=512, p=.6, q=12):
        super().__init__()
        s.t, s.p = Enc(U, nt, 0, d, h, p, q), Enc(U, np_, extra, d, h, p, q)
        s.w = nn.Parameter(torch.tensor(w0, dtype=torch.float32))
        s.k = nn.Parameter(torch.tensor([-3.5, -3.5]))
        s.d = d

    def emb_t(s, x):
        y, k = s.t(x), s.k.exp()
        return torch.cat([y[:, :s.d] * k[0], y[:, s.d:] * k[1]], 1)


def norm(x):
    """fixed standardisation of a feature block"""
    m, sd = x.mean(0), x.std(0).clamp_min(1e-3)
    return m, sd


def train(data, U, nt, np_, extra, w0, fold, steps=400, B=1400, lr=1e-3, wd=1., seed=0, log=True, **kw):
    """data: per recording dict(t trial input, p position input, g character, pas pass, off function(rows) -> [3, B, B] known parts)"""
    torch.manual_seed(seed + 10 * fold)
    rng = np.random.default_rng(seed + 10 * fold)
    net = PosNet(U, nt, np_, extra, w0, **kw).to(dev)
    o = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, steps, pct_start=.1)
    tr = [np.where(x['f'] != fold)[0] for x in data]
    tl, t0 = [], time.time()
    for k in range(steps):
        x, r = data[k % len(data)], tr[k % len(data)]
        if (k // len(data)) % 2:  # every second round of batches comes from one pass, so that drift alone cannot win
            r = r[x['pas'][r] == rng.integers(5)]
        r = torch.as_tensor(rng.permutation(r)[:B], device=dev)
        S = net.emb_t(x['t'][r].float()) @ net.p(x['p'][r].float()).T + torch.tensordot(net.w, x['off'](r), 1)
        y = torch.arange(len(r), device=dev)
        loss = (F.cross_entropy(S, y) + F.cross_entropy(S.T, y)) / 2
        o.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        o.step()
        sch.step()
        if k % 10 == 0:
            tl.append(np.log(len(r)) - loss.item())
    net.eval()
    if log:
        print(f'      network {fold}: training nats {np.mean(tl[:4]):.2f} -> {np.mean(tl[-5:]):.2f} | {time.time()-t0:.0f}s', flush=True)
    return net


def heldout(net, data, fold, scales=(0., .25, .5, .75, 1., 1.25)):
    """nats on trials of the left-out characters: within one pass and across the recording, known parts alone and with the network"""
    out = []
    for mixed in (0, 1):
        v = []
        for x in data:
            r = np.where(x['f'] == fold)[0]
            for p in range(5):
                q = r[x['pas'][r] == p] if not mixed else np.random.default_rng(p).permutation(r)[:700]
                q = torch.as_tensor(q, device=dev)
                with torch.no_grad():
                    A, B = torch.tensordot(net.w, x['off'](q), 1), embed(net, x['t'][q], 't') @ embed(net, x['p'][q], 'p').T
                    k = torch.arange(len(q), device=dev)
                    v.append([float(((torch.log_softmax(A + c * B, 1) + torch.log_softmax(A + c * B, 0))[k, k]).mean()) / 2 + np.log(len(q)) for c in scales])
        out.append(np.mean(v, 0))
    return np.array(out)


def embed(net, x, side):
    with torch.no_grad():
        return torch.cat([(net.emb_t if side == 't' else net.p)(q.float()) for q in x.split(1024)])


def train2(data, U, nt, np_, extra, w0, fold, steps=400, B=1100, lr=1e-3, wd=1., seed=0, **kw):
    """like train, with batches that hold one recording and one character fold, known parts computed beforehand"""
    torch.manual_seed(seed + 10 * fold)
    rng = np.random.default_rng(seed + 10 * fold)
    net = PosNet(U, nt, np_, extra, w0, **kw).to(dev)
    o = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, steps, pct_start=.1)
    D = [x for x in data if x['f'] != fold]
    for k in range(steps):
        x = D[rng.integers(len(D))]
        r = torch.as_tensor(rng.permutation(len(x['t']))[:B])
        S = net.emb_t(x['x'].ti[x['t'][r.to(dev)]].float()) @ net.p(x['p'][r].to(dev).float()).T + torch.tensordot(net.w, x['off'][:, r][:, :, r].to(dev).float(), 1)
        y = torch.arange(len(r), device=dev)
        loss = (F.cross_entropy(S, y) + F.cross_entropy(S.T, y)) / 2
        o.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        o.step()
        sch.step()
    net.eval()
    return net


def heldout2(nets, data, fold, scales=(0., .5, .75, 1., 1.25)):
    v = []
    for x in data:
        if x['f'] == fold:
            with torch.no_grad():
                w = sum(n.w for n in nets) / len(nets)
                A = torch.tensordot(w, x['off'].to(dev).float(), 1)
                M = sum(embed(n, x['x'].ti[x['t']], 't') @ embed(n, x['p'].to(dev), 'p').T for n in nets) / len(nets)
                k = torch.arange(len(A), device=dev)
                v.append([float((torch.log_softmax(A + c * M, 1) + torch.log_softmax(A + c * M, 0))[k, k].mean()) / 2 + np.log(len(A)) for c in scales])
    return np.mean(v, 0)
