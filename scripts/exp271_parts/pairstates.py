"""EXP271: the belief samples for a new drawing of the 300 real Task 4 shapes of one mouse, with the PAIR POOL mixed in (partem.py, mkpool.py, test: pairtest.py, arm spNN with learned shares).
The samples of the belief in use (post.py: states_<base>_<mouse>.npz, 2,048 per shape) stay as they are for the part "the shape is in the old sets". For every shape the share of "it is a pair of font halves"
is computed as in pairtest.py: old sets with their weights against the pair pool, every pair with its learned share as prior (shares of the OTHER mouse), lam = prior that a shape is such a pair at all,
temperature 3.5. That share of the 2,048 samples is drawn from the pair pictures, the rest is a random part of the old samples. Nothing is struck, no believed answer is used.
Uses the unlabelled Task 4 test recordings (hosts' FAQ of Dec 28, answer 2). Runs on this computer.
usage: pairstates.py mouse base out [lam=.3] [w=4] [pool=poolpp:pp] [pi=] [seed=5] [prior=stock|flat] [dry=1]   -> /tmp/siclink260/states_<out>_<mouse>.npz (format of post.py, for mbr.py test=1 states=<out>), /tmp/siclink262/pairstates_<out>_<mouse>.npz"""
import sys, time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
t0, m, basetag, out = time.time(), sys.argv[1], sys.argv[2], sys.argv[3]
arg = dict(lam='.3', w='4', pool='poolpp:pp', pi='', seed='5', prior='stock', dry='0', save='0', sim=''); arg.update(q.split('=') for q in sys.argv[4:])
lam, wt, temp, rng = float(arg['lam']), float(arg['w']), 3.5, np.random.default_rng(int(arg['seed']))
D = Path('/tmp/siclink260'); U = Path('/tmp/siclink262/up_bd')
z, d = np.load(U / 'b_img.npz'), dict(np.load(U / f'b_{m}.npz'))
lab, w, fam = z['lab'].astype(int), z['w'].astype('f8'), [str(x) for x in z['fam']]; n0 = len(lab)
ADD = [('poolnk', 'nk'), ('pooldn', 'dn'), ('poolpr', 'pr'), tuple(arg['pool'].split(':'))]
code = [np.load(D / f'{f}.npz')['code'][2748:] for f, _ in ADD]; nt = n0 + sum(map(len, code)); npool = len(code[3]); l_ = np.load(U / f'lin_{m}.npz')
base = np.isin(lab, [fam.index(f) for f in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam])
old = np.r_[np.where(base, 0, 1), np.ones(nt - n0 - npool, int)]         # 0: the usual sets (weight 1), 1: all added kinds (weight w)
inner = np.r_[np.where(base, np.log(w.clip(1e-300)), 0.), np.zeros(nt - n0)]
zq = np.load(D / f'{ADD[3][0]}.npz')
if arg['prior'] == 'stock':
    zp = np.load(arg['pi'] or f'/tmp/siclink262/partem_real_{"mice2" if m == "mice1" else "mice1"}.npz')      # shares learned from the OTHER mouse's shapes
    side = np.load(R / 'runs/exp262/cloud17/hv_index.npz')['side']; pa_, pb_ = zq['a'], zq['b']; q_ = side[pa_] // 2
    assert len(pa_) == npool and (side[pa_] % 2 == 0).all() and (side[pb_] == side[pa_] + 1).all()
    pos = np.zeros(len(side), int)
    for k_ in range(4): pos[side == k_] = np.arange((side == k_).sum())
    lpi = zp['rho'][q_] + np.where(q_ == 0, zp['a0'][pos[pa_] % len(zp['a0'])], zp['a1'][pos[pa_] % len(zp['a1'])]) + np.where(q_ == 0, zp['b0'][pos[pb_] % len(zp['b0'])], zp['b1'][pos[pb_] % len(zp['b1'])])
else:                                                                  # prior=flat: a pool that was NOT picked with the recordings (frames.py): its pictures share lam alike
    lpi = np.full(npool, -np.log(npool)); pa_ = pb_ = np.arange(npool)
inner[nt - npool:] = lpi
P, at = np.empty((nt, d['P'].shape[1]), 'f4'), n0; P[:n0] = d.pop('P')
for (f, e), c in zip(ADD, code):
    x = np.load(D / f'e_{m}_6_{e}.npz')['pred']; assert len(x) == len(c) + 2748, (f, len(x), len(c))
    for a in range(0, len(c), 65536): b = min(a + 65536, len(c)); P[at + a:at + b] = x[2748 + a:2748 + b].astype('f4') @ l_['lin'] + l_['off']
    del x; at += len(c)
assert at == nt and np.isfinite(P).all()
H, noise = d['H'], d['noise']
Lw = np.linalg.cholesky(np.linalg.inv((H @ H.T + np.diag(noise**2 / 20)).astype('f8'))).astype('f4')
for a in range(0, nt, 65536): P[a:a + 65536] = P[a:a + 65536] @ Lw
hw = .5 * (P**2).sum(1)
ok = np.ones(nt, bool); ok[d['held']] = False                            # the measured check characters are never candidates
from dec import data
dd = data(m, 6, '_famb', 300, .5, None, 'oofu'); assert np.allclose(H, dd['H']); Y = dd['Q'].astype('f4') @ Lw; assert len(Y) == 300
W_old = np.exp(inner[:nt - npool][ok[:nt - npool]] + np.log(wt) * old[ok[:nt - npool]]).sum()
lw = np.r_[np.log(wt) * old, np.full(npool, np.log(lam / (1 - lam) * W_old))] + inner + np.where(ok, 0., -1e9)
print(f'{m}: {nt - npool} old candidates, {npool} pair pictures holding {np.exp(lpi).sum():.3f} of the prior of the pair space; lam {lam}, added kinds x{wt:g} | {time.time() - t0:.0f}s', flush=True)
zs = np.load(D / f'states_{basetag}_{m}.npz'); idx0, C = zs['idx'], zs['idx'].shape[1]; assert float(zs['temp']) == temp and idx0.shape[0] == 300
truth = None
if arg['sim']:                                                         # EXP273: SIMULATED shapes in place of the real ones: sim=file.npz with 'truth' (300 positions in the pool) and 'seed';
    zt = np.load(arg['sim']); truth = zt['truth'].astype(int); assert len(truth) == 300                 # response = the model's prediction + model error + noise of 20 repeats (unit normal in this turned space);
    Y = P[nt - npool + truth] + np.random.default_rng(int(zt['seed'])).normal(size=(300, P.shape[1])).astype('f4')      # the true picture itself is struck from the candidates (nobody draws exactly like the hosts)
ZO, RP = np.zeros(300), np.zeros((300, npool), 'f4')
rho, lead, topp, take = np.zeros(300), np.zeros(300), np.zeros(300, int), []
for c_ in np.array_split(np.arange(300), 10):
    raw = Y[c_] @ P.T - hw; e = raw / temp + lw.astype('f4')
    eo, ep = e[:, :nt - npool], e[:, nt - npool:]; mo, mp = eo.max(1), ep.max(1)
    if truth is not None: raw[np.arange(len(c_)), nt - npool + truth[c_]] = -1e9; e = raw / temp + lw.astype('f4'); eo, ep = e[:, :nt - npool], e[:, nt - npool:]; mo, mp = eo.max(1), ep.max(1)
    zo, zpp = mo + np.log(np.exp(eo - mo[:, None]).sum(1)), mp + np.log(np.exp(ep - mp[:, None]).sum(1)); ZO[c_] = zo; RP[c_] = raw[:, nt - npool:]
    rho[c_] = 1 / (1 + np.exp(zo - zpp)); topp[c_] = ep.argmax(1)
    lead[c_] = (raw[:, nt - npool:] + np.where(ok[nt - npool:], 0, -1e9)).max(1) - (raw[:, :nt - npool] + np.where(ok[:nt - npool], 0, -1e9)).max(1)      # plain fit: best pair picture minus best old candidate
    pp = np.exp(ep - mp[:, None]).astype('f8'); pp /= pp.sum(1, keepdims=True)
    for j, s in enumerate(c_):
        k = int(round(C * rho[s])); take.append(rng.choice(npool, k, p=pp[j]) if k else np.zeros(0, int))
    del raw, e
del P
if int(arg['dry']):                                                    # dry=1: only the numbers per shape, no belief file
    np.savez(f'/tmp/siclink262/pairstates_{out}_{m}.npz', rho=rho, lead=lead, top=topp, lam=lam)
    if int(arg['save']): np.savez(f'/tmp/siclink262/rawp_{out}_{m}.npz', rawp=RP, zo=ZO, lwold=np.log(W_old), temp=temp)      # save=1 (EXP273): plain fit of every pool picture per shape, log sum of the old sets (with their weights, at this temperature)
    print(f'{m} {arg["pool"]}: share of the belief on the pool: mean {rho.mean():.3f}, above .5 in {int((rho > .5).sum())} of 300 shapes, above .9 in {int((rho > .9).sum())} | plain fit, best pool picture minus best old candidate: mean {lead.mean():+.1f} nats, above 0 in {int((lead > 0).sum())}, above +5 in {int((lead > 5).sum())}, above +10 in {int((lead > 10).sum())} | {time.time() - t0:.0f}s'); sys.exit()
used, inv = np.unique(np.concatenate(take + [topp]), return_inverse=True); pim = zq['images'][2748:][used]; nb = len(zs['images'])
idx, at = np.empty((300, C), 'i4'), 0
for s in range(300):
    k = len(take[s]); idx[s, :k] = nb + inv[at:at + k]; at += k
    idx[s, k:] = idx0[s, rng.permutation(C)[:C - k]]
    idx[s] = idx[s, rng.permutation(C)]                                   # mixed, so that a start taken from sample number K (mbr.py drawK) is a fair draw
best = np.where(rho >= .5, nb + inv[at:at + 300], zs['best'])               # start "best": the best pair picture where the shape is more likely a pair than not
np.savez(D / f'states_{out}_{m}.npz', images=np.concatenate([zs['images'], pim]), idx=idx, best=best, best_at=zs['best_at'], top=zs['top'], temp=temp)
np.savez(f'/tmp/siclink262/pairstates_{out}_{m}.npz', rho=rho, lead=lead, top_a=pa_[topp], top_b=pb_[topp], lam=lam)
print(f'{m}: share of the belief on pair pictures: mean {rho.mean():.2f}, above .5 in {int((rho > .5).sum())} of 300 shapes, above .9 in {int((rho > .9).sum())}, below .05 in {int((rho < .05).sum())} | '
      f'plain fit, best pair picture minus best old candidate: mean {lead.mean():+.1f} nats, above 0 in {int((lead > 0).sum())}, above +5 in {int((lead > 5).sum())}, above +10 in {int((lead > 10).sum())} | '
      f'{len(used)} pair pictures among the samples | {time.time() - t0:.0f}s')
