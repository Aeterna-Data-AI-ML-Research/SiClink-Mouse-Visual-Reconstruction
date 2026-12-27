"""EXP262: are the new Task 4 shapes halves of ANY two characters of the hosts' font put together (halves3.py: halves of the 2,748 TRAINING characters only)? The pictures for that test.
Every half is predicted ALONE; fonthalves2.py scores all pairs by adding the two responses. Halves that look the same (blurred 16 x 16, likeness > .975) are kept once; the halves of training characters are always kept.
Order in hv_0.npz: 2,748 training pictures | single halves | pairs with parts left in place (to fit the sum rule) | pairs with cuts that meet, centred (yardstick: what a program would draw).
Public font and training pictures only.      usage: fonthalves.py out_dir"""
import sys
import time
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
import halves3
t0, O, N = time.time(), Path(sys.argv[1]), 2748
z = np.load('/tmp/siclink260/pool.npz')
base = z['images'][z['kind'] <= 1]
assert len(base) == N + 26880
rng = np.random.default_rng(11)
g = np.arange(64)
S, side, src, cutp = [], [], [], []
for axis, (s0, s1) in ((1, (0, 1)), (0, (2, 3))):
    x = base if axis == 1 else base.transpose(0, 2, 1)
    pos, ink = halves3.cut(base, axis)
    b = x >= 128
    a_ink, b_ink = (b * (g[None, None] < pos[:, None, None])).sum((1, 2)), (b * (g[None, None] >= pos[:, None, None])).sum((1, 2))
    ok = np.flatnonzero((ink <= 2) & (a_ink >= 40) & (b_ink >= 40))
    for s, mask in ((s0, g[None] < pos[ok][:, None]), (s1, g[None] >= pos[ok][:, None])):
        h = x[ok] * mask[:, None, :].astype('u1')
        f = h.reshape(len(h), 16, 4, 16, 4).mean((2, 4)).reshape(len(h), 256).astype('f4')
        f = .5 * f + .125 * sum(np.roll(f.reshape(-1, 16, 16), d, a).reshape(-1, 256) for d in (-1, 1) for a in (1, 2))
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        keep = list(np.flatnonzero(ok < N))
        rest = np.flatnonzero(ok >= N)
        F = f[keep]
        for i in range(0, len(rest), 400):
            r = rest[i:i + 400]
            r = r[(f[r] @ F.T).max(1) <= .975]
            new = []
            for q in r:
                if not new or (f[new] @ f[q]).max() <= .975:
                    new.append(q)
            keep += new
            F = np.concatenate([F, f[new]]) if new else F
        keep = np.array(keep)
        y = h[keep]
        S.append(np.ascontiguousarray(y if axis == 1 else y.transpose(0, 2, 1)))
        side += [s] * len(keep); src += ok[keep].tolist(); cutp += pos[ok[keep]].tolist()
        print(f'side {s}: {len(ok)} characters with a clean cut, {len(keep)} different halves | {time.time() - t0:.0f}s', flush=True)
S, side, src, cutp = np.concatenate(S), np.array(side), np.array(src), np.array(cutp)
pa, pb, pk, X = [], [], [], []
for kind, n in ((0, (3000, 1500)), (1, (3000, 1500))):          # 0: parts in place, 1: cuts meet, centred
    for q, (s0, s1) in enumerate(((0, 1), (2, 3))):
        a, b = rng.choice(np.flatnonzero(side == s0), n[q]), rng.choice(np.flatnonzero(side == s1), n[q])
        if kind == 0:
            x = np.maximum(S[a], S[b])
        else:
            pos = halves3.cut(base, 1 - q)[0]
            x = halves3.images(base, 0 if q == 0 else 2, src[a], src[b], pos)
        X.append(x); pa.append(a); pb.append(b); pk.append(np.full(len(a), 2 * kind + q))
X = np.concatenate(X)
O.mkdir(parents=True, exist_ok=True)
np.savez(O / 'hv_0.npz', images=np.concatenate([base[:N], S, X]))
np.savez(O / 'hv_index.npz', side=side, src=src, cut=cutp, pa=np.concatenate(pa), pb=np.concatenate(pb), pk=np.concatenate(pk), variant=np.concatenate(pk))
print(f'{len(S)} halves, {len(X)} pairs written | pairs possible: left/right {(side == 0).sum() * (side == 1).sum():,}, upper/lower {(side == 2).sum() * (side == 3).sum():,} | {time.time() - t0:.0f}s')
