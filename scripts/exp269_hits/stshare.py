"""EXP269: how much of the belief of the real shapes would go to a candidate set that is NOT in the package's belief (structure set poolst; border set; rare Plangothic) if it were added?
Plain evidence of the response model (no regression / matching networks), 20 repeats, temperature 3.5, weights as in belief r7 (old kinds 1, added kinds W). The same for the 343 measured check
characters at 5 repeats (true picture and near relatives struck out of the old kinds): share that the added set takes away there.
A DIAGNOSIS on this computer for the real shapes (reads the Task 4 test recordings); nothing is fed into a drawing.     usage: stshare.py mouse [W=4]"""
import sys, time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import data
t0, m = time.time(), sys.argv[1]; W = float(sys.argv[2]) if len(sys.argv) > 2 else 4.
D = Path('/tmp/siclink260'); U = Path('/tmp/siclink262/up_bd'); TEMP = 3.5
z, d = np.load(U / 'b_img.npz'), dict(np.load(U / f'b_{m}.npz')); lab, fam = z['lab'].astype(int), [str(x) for x in z['fam']]; l_ = np.load(U / f'lin_{m}.npz')
dd = data(m, 6, '_famb', 300, .5, None, 'oofu'); Q = dd['Q'].astype('f4'); H, noise = d['H'], d['noise']; assert np.allclose(H, dd['H']) and np.allclose(noise, dd['noise'])
L20 = np.linalg.cholesky(np.linalg.inv((H @ H.T + np.diag(noise**2 / 20)).astype('f8'))).astype('f4'); L5 = np.linalg.cholesky(np.linalg.inv((H @ H.T + np.diag(noise**2 / 5)).astype('f8'))).astype('f4')
k_ = np.random.default_rng(21).permutation(len(d['held']))[:343]; h = d['held'][k_]; Yc = d['one'][k_].astype('f4')
bits = z['bits']; unp = lambda b: np.unpackbits(b, axis=-1).astype('f4'); Bh = unp(bits[h]); sh = Bh.sum(1)
base = np.isin(lab, [fam.index(f) for f in ('known', 'font', 'halves', 'strokes', 'rare', '24 families') if f in fam]); wb = np.where(base, z['w'].astype('f8'), W)
def lse(e, lw, strike=None):                                             # log of the summed belief of a set, and its best evidence, per shape
    x = e / TEMP + lw[None]
    if strike is not None: x[strike] = -1e9
    mx = x.max(1); return mx + np.log(np.exp(x - mx[:, None]).sum(1)), e.max(1)
def run(P, lw, pics=None):
    """P raw predictions [n, 300]; returns per real shape and per check character the log mass and best evidence"""
    out = []
    for q, L, strike in ((Q, L20, False), (Yc, L5, True)):
        ms, bs = [], []
        for a in range(0, len(P), 32768):
            Wt = P[a:a + 32768].astype('f4') @ L; e = (q @ L) @ Wt.T - .5 * (Wt**2).sum(1); s = None
            if strike and pics is not None:
                B = unp(pics[a:a + 32768]); x = Bh @ B.T; s = x / (sh[:, None] + B.sum(1)[None] - x) > .5
            a_, b_ = lse(e, lw[a:a + 32768], s); ms.append(a_); bs.append(b_)
        ms = np.stack(ms); mx = ms.max(0); out.append((mx + np.log(np.exp(ms - mx).sum(0)), np.max(bs, 0)))
    return out
okh = np.ones(len(lab), bool); okh[d['held']] = False                    # check characters are never candidates of themselves
P0 = d.pop('P'); lw0 = np.log(wb); r_in = [run(P0, np.where(okh, lw0, -1e9), bits)]; print('belief sets: package pictures', len(P0), f'| {time.time() - t0:.0f}s', flush=True); del P0
for f, e in (('poolnk', 'nk'), ('pooldn', 'dn'), ('poolpr', 'pr')):
    x = np.load(D / f'e_{m}_6_{e}.npz')['pred'][2748:]; n = len(x); r_in.append(run(_P := np.concatenate([x[a:a + 65536].astype('f4') @ l_['lin'] + l_['off'] for a in range(0, n, 65536)]), np.full(n, np.log(W)))); del x, _P
    print('   +', f, n, f'| {time.time() - t0:.0f}s', flush=True)
def tot(rs, i): ms = np.stack([r[i][0] for r in rs]); mx = ms.max(0); return mx + np.log(np.exp(ms - mx).sum(0)), np.max([r[i][1] for r in rs], 0)
(inR, bR), (inC, bC) = tot(r_in, 0), tot(r_in, 1)
for name, f, e in (('structure set', 'poolst', 'st'), ('border set', 'poolborder', 'bd')):
    x = np.load(D / f'e_{m}_6_{e}.npz')['pred'][2748:]; im = np.load(D / f'{f}.npz')['images'][2748:]; assert len(x) == len(im), (len(x), len(im))
    P = x.astype('f4') @ l_['lin'] + l_['off']; pk = np.packbits((im >= 128).reshape(len(im), -1), axis=1)
    for w in (1., W):
        (aR, eR), (aC, eC) = run(P, np.full(len(P), np.log(w)))                                   # nothing struck out for the check characters: would the set pull belief away from the truth's neighbourhood?
        sR, sC = 1 / (1 + np.exp(inR - aR)), 1 / (1 + np.exp(inC - aC))
        print(f'{m} {name} ({len(P)} pictures) at weight {w:g}: REAL shapes: mean share of the belief {sR.mean():.3f}, shapes above .5: {int((sR > .5).sum())}, above .9: {int((sR > .9).sum())}; best picture of the set beats the best of the package by more than 0 / 5 / 10 nats in {int((eR > bR).sum())} / {int((eR > bR + 5).sum())} / {int((eR > bR + 10).sum())} shapes'
              f' || CHECK characters (5 repeats): mean share {sC.mean():.3f}, above .5: {int((sC > .5).sum())} of {len(sC)} | {time.time() - t0:.0f}s', flush=True)
    np.save(f'/tmp/siclink262/stshare_{m}_{e}.npy', np.stack([1 / (1 + np.exp(inR - aR)), eR - bR]))
