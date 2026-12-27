"""EXP262: names of the clear hits: real shapes whose best candidate leads every clearly different picture (overlap of the strokes below .7) by a wide margin (corrected error, temperature 1.5), with layout and sort; yardstick: simulated shapes of which the true picture is struck out
(how wide are the margins when the truth is NOT in the lists?).     A DIAGNOSIS on this computer, nothing is fed back.      usage: hitnames.py mouse [rows]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image
from diag import load, D
m = sys.argv[1]; d = load(m); P, q, lab, fam, ink = d['P'], d['q'], d['lab'], d['fam'], d['ink']; rng = np.random.default_rng(0); R = Path(__file__).resolve().parents[2]
ids = {int(p[0][2:], 16): p[2] for p in (l.rstrip('\n').split('\t') for l in open(D / 'dl_ids/ids.txt', encoding='utf8')) if len(p) >= 3 and p[0].startswith('U+')}
rw = np.r_[np.flatnonzero(lab <= 1), np.flatnonzero(lab == fam.index('rare'))]; code = np.r_[[ord(c) for c in np.load(D / 'names.npz')['names']], np.load(R / 'runs/exp262/cloud20/plango.npz')['code'].astype(int)]; nm = dict(zip(rw.tolist(), code.tolist()))
bits = lambda j: np.unpackbits(np.asarray(d['bits'][j]), axis=-1).astype(bool); light = np.flatnonzero(ink < .21); sim = np.sort(rng.choice(light, 300, replace=False)); x = np.asarray(P[sim]) + rng.normal(size=(300, 300)).astype('f4'); A = np.concatenate([q, x]); K = 2000
top, val = np.zeros((600, 0), 'i8'), np.zeros((600, 0), 'f4')
for a in range(0, len(P), 40000):
    W = np.asarray(P[a:a + 40000]); e = (A @ W.T - .5 * (W**2).sum(1)) / 1.5; k = min(K, e.shape[1]); j = np.argpartition(-e, k - 1, 1)[:, :k]; top = np.concatenate([top, j + a], 1); val = np.concatenate([val, np.take_along_axis(e, j, 1)], 1); o = np.argsort(-val, 1)[:, :K]; top, val = np.take_along_axis(top, o, 1), np.take_along_axis(val, o, 1)
rows = []
for i in range(600):
    t, v = top[i], val[i]; B = bits(t).astype('f4')
    if i >= 300: g = bits(sim[i - 300:i - 299])[0].astype('f4'); u = B @ g; keep = u / (B.sum(1) + g.sum() - u) < .75; t, v, B = t[keep], v[keep], B[keep]          # truth and close copies struck out
    u = B @ B[0]; far = np.flatnonzero(u / (B.sum(1) + B[0].sum() - u) < .55); f = far[0] if len(far) else len(t) - 1; rows.append((v[0] - v[f], i, int(t[0]), int(t[f]), ((A[i] - P[t[0]])**2).mean()))
r_, s_ = np.array([r[0] for r in rows[:300]]), np.array([r[0] for r in rows[300:]]); print(f'{m}: margin over the next clearly different picture, shapes above 2 / 4 / 6 / 10 nats: real {[(r_ > v).sum() for v in (2, 4, 6, 10)]}, simulated with the truth struck out {[(s_ > v).sum() for v in (2, 4, 6, 10)]} (of 300)')
rows = sorted(rows[:300], reverse=True); n = lambda b: (lambda c: f'{chr(c)} U+{c:X} {ids.get(c, "")}' if c else '-')(nm.get(b, 0)); print('   sorts of the best candidate, margin > 4:', dict(zip(*np.unique([fam[max(lab[r[2]], 1)] for r in rows if r[0] > 4], return_counts=True))), '| all 300:', dict(zip(*np.unique([fam[max(lab[r[2]], 1)] for r in rows], return_counts=True))))
for r in rows[:int(sys.argv[2]) if len(sys.argv) > 2 else 30]: print(f'   #{r[1]:3d} margin {r[0]:5.1f} misfit {r[4]:.2f} {fam[max(lab[r[2]], 1)]:13s} {n(r[2]):26s} | then {fam[max(lab[r[3]], 1)]:13s} {n(r[3])}')
f = np.load(R / f'runs/exp260_task4/final_{m}_m.npz'); f = f[f.files[0]]; z = lambda j: bits(np.array([j]))[0].reshape(64, 64) * 255.
g = np.concatenate([np.concatenate([z(r[2]), z(r[3]), f[r[1]].reshape(64, 64) * (255 if f.max() <= 1 else 1), np.full((6, 64), 90.)], 0) for r in rows[:60]], 1); Image.fromarray(np.concatenate(np.split(g, 3, 1), 0).clip(0, 255).astype('u1')).save(f'/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/hits_{m}.png')
