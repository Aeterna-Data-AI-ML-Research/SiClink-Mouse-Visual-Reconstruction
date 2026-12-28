"""EXP262: the belief about the 300 real shapes of a mouse over the wide practice set (poolxv, 397,261 images) AND the 640,000 simple signs (bigpool), worked through in pieces because it does not fit into this computer's memory;
then `samples` images per shape are drawn from it for mbr.py test=1 states=. Belief of an image = weight x exp(evidence of the response model / temperature + extra evidence (realev.py: regression, matching networks)).
Inference only: nothing is learned from the test recordings, all weights were fixed before. Runs on the Mac only.
writes /tmp/siclink260/states_{out}_{mouse}.npz      usage: post.py mouse out weights_xv temp reg net [big=_bigG] [more=halfpool:_halfG] [norm=1] [samples=2048] [nets=n2] [imgw=] [rare=] [lincheck=] [fix=1]      big=none: without the simple signs"""
import sys
import time
import zipfile
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
sys.path.insert(0, '/tmp/siclink262/scripts/exp260_task4')
import regev
from dec import T, data
t0, (m, out, w0), (temp, ra, nb) = time.time(), sys.argv[1:4], [float(x) for x in sys.argv[4:7]]
arg = dict(a.split('=') for a in sys.argv[7:])
big, C, N, dev = arg.get('big', '_bigG'), int(arg.get('samples', 2048)), 2748, 'mps'
w0 = np.array([float(x) for x in w0.split(',')])


def rows(path, name, n=16384, skip=0):
    """blocks of an array inside an uncompressed npz, without reading all of it"""
    with zipfile.ZipFile(path) as z, z.open(name + '.npy') as f:
        v = np.lib.format.read_magic(f)
        shape, order, dt = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        assert not order
        k = int(np.prod(shape[1:])) * dt.itemsize
        f.read(skip * k)
        for i in range(skip, shape[0], n):
            c = min(n, shape[0] - i)
            yield np.frombuffer(f.read(c * k), dt).reshape(c, *shape[1:])


d, f6 = data(m, 6, '_GXV', 300, .5, None, 'oofg'), np.load(T / f'f_{m}_6.npz')
kind = np.load(T / 'poolxv.npz')['kind']
n = np.bincount(kind, minlength=52)
w = np.zeros(52)
w[:len(w0)] = w0
if big != 'none':
    kb = 40 + np.load(T / 'bigpool.npz')['fam'][N:].astype('i2')
    nb_ = np.bincount(kb, minlength=52)
    for new, old in [(40, 3)] + [(41 + i, 30 + i) for i in range(4)]:              # the big families take over the total weight of the small ones, as in widepool3.py
        w[new], w[old] = w[old] * n[old] / nb_[new], 0
    kind = np.concatenate([kind, kb])
if 'more' in arg:                                                                   # more=halfpool:_halfG  further halves and thirds (halfpool.py), kinds 5 and 6; same total weight per sort, spread evenly
    mp, me = arg['more'].split(':')
    kind = np.concatenate([kind, 5 + np.load(T / f'{mp}.npz')['fam'][N:].astype('i2')])
    c0, c1 = n, np.bincount(kind, minlength=52)
    two, three = w[2] * c0[2] + w[5] * c0[5], w[6] * c0[6]
    w[2] = w[5] = two / (c1[2] + c1[5])
    w[6] = three / c1[6]
if 'lincheck' in arg:                                                               # lincheck=folder: the matrices used on the rented machine are the ones of this run
    q_ = np.load(f"{arg['lincheck']}/linG_{m}.npz")
    assert np.abs(q_['lin'] - d['lin']).max() < 1e-4 * np.abs(d['lin']).max() and np.abs(q_['off'] - d['off']).max() < 1e-3
sub = [kind.astype('i8')]                                                          # finer labels for kinds=1: kind, and for the added sets 1000 * kind + the set's own code
extra = [e.split(':') for e in arg['rare'].split(',')] if 'rare' in arg else []      # rare=poolrr:_rrG:1  further real characters (plango.py), kinds 45, 46 ..., each picture with this multiple of the weight of another font character
for i, (rp, re_, rw) in enumerate(extra):
    kind = np.concatenate([kind, np.full(len(np.load(T / f'{rp}.npz')['code']) - N, 45 + i, kind.dtype)])
    sub.append(1000 * (45 + i) + np.load(T / f'{rp}.npz')['code'][N:].astype('i8'))
    w[45 + i] = float(rw) * w[1]
print('weights', ','.join(f'{x:.5f}'.rstrip('0').rstrip('.') for x in w), flush=True)
lw = np.where(w > 0, np.log(w.clip(1e-30)), -1e9)[kind].astype('f4')
if 'emw' in arg:                                                                    # emw=file (EXP265): weights per finer kind learned from the 300 real responses by EM (exp265_resp/emdiag.py); LEARNS FROM THE TASK 4 TEST RECORDINGS
    z_ = np.load(arg['emw']); sc = np.concatenate(sub); sc = np.where(sc >= 50000, 45000, sc)
    f_ = dict(zip(z_['sub'].tolist(), z_['logf'].tolist())); assert set(np.unique(sc[lw > -1e8]).tolist()) <= set(f_)
    lw = lw + np.array([f_.get(v, 0.) for v in np.unique(sc)], 'f4')[np.searchsorted(np.unique(sc), sc)]
    print(f'learned kind weights: log factor from {min(f_.values()):.1f} to {max(f_.values()):.1f}', flush=True)
if 'imgw' in arg:                                                                   # imgw=name: one further weight per picture (priorfit.py, learned from training characters), same order: poolxn, then the simple signs
    g_ = np.load(T / f"imgw_{arg['imgw']}.npy")
    assert g_.shape == lw.shape and np.isfinite(g_).all() and 'more' not in arg
    lw = lw + g_.astype('f4')
# response model
ERR = (d['H'] @ d['H'].T).astype('f8')
if arg.get('fix'):                                                                  # fix=1: model error corrected per direction by the check characters of the held-out models (errfix.py, training recordings only): in the directions the networks learned, the training characters vary too much
    r0, D_ = d['res'].astype('f8'), np.sqrt(np.load(f'/tmp/siclink262/errfix_{m}.npz')['ratio'])
    C0 = r0.T @ r0 / len(r0)
    l_, q_ = np.linalg.eigh(.2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(d['noise']**2 / d['K']))
    e_ = np.diag(ERR).copy()
    ERR = D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_
    print('model error per direction, old -> corrected: ' + ', '.join(f'{a_}-{b_}: {e_[a_:b_].mean():.3f} -> {np.diag(ERR)[a_:b_].mean():.3f}' for a_, b_ in ((0, 10), (10, 30), (30, 60), (60, 100), (100, 300))), flush=True)
L = np.linalg.cholesky(np.linalg.inv(ERR + np.diag(d['noise']**2 / 20))).astype('f4')
y = d['Q'] @ L
# matching networks, as in realev.py
c = torch.load(f'/tmp/siclink262/clipfull_{arg.get("nets", "n2")}_{m}.pt', map_location='cpu', weights_only=False)
Wc = c['W'].numpy()
prep = lambda v: ((torch.as_tensor(v.astype('f4') @ Wc) @ c['V'] - c['c0']) / c['sy']).float()
Ytr, Yq = prep(f6['tr'].mean(1)), prep(f6['te'].mean(1))
act = F.gelu
side = lambda s, k, x: x @ s[f'{k}.lin.weight'].T + s[f'{k}.lin.bias'] + act(x @ s[f'{k}.net.1.weight'].T + s[f'{k}.net.1.bias']) @ s[f'{k}.net.4.weight'].T + s[f'{k}.net.4.bias']
nets = []
for i, s in enumerate(c['nets']):
    s = {k: v.to(dev) for k, v in s.items()}
    b = np.flatnonzero(c['folds'][i // 5] == i % 5)
    yt, yq = (F.normalize(side(s, 'y', v.to(dev)), dim=1) * s['t'].exp() for v in (Ytr[b], Yq))
    nets.append((s, yt, yq, np.log(len(b))))
mu, U = c['mu'].to(dev), c['U'].to(dev)
# directions of the regression: training characters and every 7th image of the old practice set
some = np.flatnonzero(np.load(T / 'poolxv.npz')['kind'] <= 7)
some = np.r_[np.arange(N), some[some >= N][::7]]
img = np.load(T / 'poolxv.npz')['images'][some]
n_, s1, s2 = 0, 0, 0
for i in range(0, len(img), 2048):
    x = regev.features(img[i:i + 2048], dev) - mu
    n_, s1, s2 = n_ + len(x), s1 + x.sum(0).cpu().double(), s2 + (x.T @ x).cpu().double()
B = torch.linalg.eigh(s2 / n_ - torch.outer(s1 / n_, s1 / n_))[1].flip(1)[:, :300].float().to(dev)
G0 = torch.cat([((regev.features(img[i:i + 2048], dev) - mu) @ B).cpu() for i in range(0, len(img), 2048)])
V2 = torch.linalg.eigh(torch.cov((G0 - G0[:N].mean(0)).T.double()))[1].flip(1)[:, :150]
G0 = G0[:N]
del img
print(f'{m}: ready {time.time() - t0:.0f}s', flush=True)
lp, at = np.zeros((300, len(kind)), 'f4'), 0
nx, ex = ('poolxn', '_GXN') if arg.get('norm') else ('poolxv', '_GXV')                # norm=1: images drawn like the hosts' pictures (normalise.py), predictions _GXN and _bigGN
src = [(T / f'{nx}.npz', T / f'e_{m}_6{ex}.npz', 0)] + ([] if big == 'none' else [(T / ('bigpooln.npz' if arg.get('norm') else 'bigpool.npz'), T / f'e_{m}_6{big}.npz', N)]) + ([(T / f'{mp}.npz', T / f'e_{m}_6{me}.npz', N)] if 'more' in arg else []) + [(T / f'{rp}.npz', T / f'e_{m}_6{re_}.npz', N) for rp, re_, _ in extra]
with torch.no_grad():
    for a, b, skip in src:
        for im, pr in zip(rows(a, 'images', skip=skip), rows(b, 'pred', skip=skip)):
            X = (pr.astype('f4') if pr.shape[1] == 300 else pr.astype('f4') @ d['lin'] + d['off']) @ L         # 300 columns: already in the directions of the belief (cloud/job115.sh, matrices checked below)
            v = (y @ X.T - .5 * (X**2).sum(1)) / temp
            Gr, Ln = [], []
            for i in range(0, len(im), 2048):
                x = regev.features(im[i:i + 2048], dev) - mu
                Gr.append((x @ B).cpu())
                g, q = (x @ U) / c['sx'] * 2, 0
                for s, yt, yq, ln in nets:
                    e = F.normalize(side(s, 'x', g), dim=1).T
                    q = q + nb * (yq @ e) - (torch.logsumexp(nb * (yt @ e), 0) - ln)
                Ln.append((q / len(nets)).cpu().numpy())
            R = regev.evidence(d['Y'], np.arange(N), d['Q'], torch.cat([G0] + Gr), np.arange(N, N + len(im)), 'curved', a=ra, V=V2, say=at == 0).numpy()
            lp[:, at:at + len(im)] = v + np.concatenate(Ln, 1) + R + lw[at:at + len(im)]
            at += len(im)
        print(f'{m}: {at} images | {time.time() - t0:.0f}s', flush=True)
assert at == len(kind) and np.isfinite(lp).all()
if 'kinds' in arg:                                                                  # kinds=1 (EXP265, diagnosis): per shape and finer kind the log mass with and without the weights, then stop
    sub = np.concatenate(sub); assert len(sub) == len(kind)
    ug = np.unique(sub); t_ = torch.as_tensor(lp); tw = torch.as_tensor(lw)
    A_ = np.stack([torch.logsumexp(t_[:, torch.as_tensor(sub == g_)], 1).numpy() for g_ in ug], 1)
    B_ = np.stack([torch.logsumexp(t_[:, torch.as_tensor(sub == g_)] - tw[torch.as_tensor(sub == g_)], 1).numpy() for g_ in ug], 1)
    np.savez(f'/tmp/siclink262/kindmass_{out}_{m}.npz', sub=ug, withw=A_, without=B_, n=np.array([(sub == g_).sum() for g_ in ug]), w=np.array([np.exp(lw[sub == g_].astype('f8')).sum() for g_ in ug]))
    if arg['kinds'] == '2':                                                         # kinds=2: also every picture of the building programs on its own (how fast does the evidence grow with the number of pictures?) and the best picture of every other kind
        pc = (sub // 1000 == 48); np.savez(f'/tmp/siclink262/picmass_{out}_{m}.npz', code=sub[pc] % 1000, lp=(lp[:, pc] - lw[pc]).astype('f4'), best=np.stack([(t_[:, torch.as_tensor(sub == g_)] - tw[torch.as_tensor(sub == g_)]).max(1)[0].numpy() for g_ in ug], 1), sub=ug)
    print(f'{m}: masses of {len(ug)} finer kinds saved | {time.time() - t0:.0f}s')
    sys.exit()
rng, idx, top, best = np.random.default_rng(262), np.zeros((300, C), 'i8'), np.zeros(300), np.zeros(300, 'i8')
eff = np.zeros(300)
for i in range(300):
    q = np.exp((lp[i] - lp[i].max()).astype('f8'))
    q /= q.sum()
    idx[i], top[i], best[i], eff[i] = rng.choice(len(q), C, p=q), q.max(), q.argmax(), 1 / (q**2).sum()
if big == 'none' and (T / f'evreal_{arg.get("check", "-")}_{m}.npy').exists():     # against realev.py on the same images
    ev = np.load(T / f'evreal_{arg["check"]}_{m}.npy', mmap_mode='r')
    k = np.arange(0, len(kind), 50)
    P = (d['P'][k] @ L)
    mine = lp[:, k] - lw[k] - (y @ P.T - .5 * (P**2).sum(1)) / temp
    print(f'check against realev.py: correlation {np.corrcoef(mine.ravel(), np.asarray(ev[:, k]).ravel())[0, 1]:.4f}, mean difference {(mine - ev[:, k]).mean():+.3f}, typical {np.abs(mine - ev[:, k]).mean():.3f}')
u, inv = np.unique(np.r_[idx.ravel(), best], return_inverse=True)
got, at = [], 0
for a, _, skip in src:
    for im in rows(a, 'images', skip=skip):
        j = u[(u >= at) & (u < at + len(im))] - at
        got.append(im[j].copy())
        at += len(im)
np.savez(T / f'states_{out}_{m}.npz', images=np.concatenate(got), idx=inv[:300 * C].reshape(300, C).astype('i4'), best=inv[300 * C:], best_at=best, top=top, temp=temp)
print(f'{m}: {len(u)} different images drawn, effective number of images per shape {np.median(eff):.0f} (10% {np.quantile(eff, .1):.0f}, 90% {np.quantile(eff, .9):.0f}) | {time.time() - t0:.0f}s')
