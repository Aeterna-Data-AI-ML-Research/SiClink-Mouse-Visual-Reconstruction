"""EXP262, Dec 27, 12:15: many more pictures of the stroke kinds of the broad practice set, for a rented machine with many processor cores: 1 mixed, 2 altered, 3 replaced (newkinds.py, other random numbers), 4 strokes out (one to four strokes of a character left away).
Learning curve before (broadgpu_half.py): every doubling of the added pictures brings mouse 1 +1.2 points on held-out kinds, mouse 2 nothing. No recording is read.
usage: dense.py prepare dump.txt out.pkl  (on the Mac: stroke lists of the characters)      dense.py make in.pkl out.npz [each=135000] [procs=110]"""
import pickle, sys, time
import numpy as np
from multiprocessing import get_context
import newkinds as nk


def out(r, C, small):
    A = C[r.integers(len(C))]; k = int(r.integers(1, 5))
    if len(A) - k < 3: return None
    d = set(r.choice(len(A), k, replace=False).tolist()); return [s for i, s in enumerate(A) if i not in d]


def init(p):
    global C, S; C, S = pickle.load(open(p, 'rb'))


def work(a):
    kind, seed, n = a; r = np.random.default_rng([kind, 5000 + seed]); f = (nk.mixed, nk.altered, nk.replaced, out)[kind - 1]; o = []
    for _ in range(40 * n):
        s = f(r, C, S)
        if s is None: continue
        x = nk.render(s)
        if x is not None: o.append(x)
        if len(o) == n: break
    return kind, np.stack(o)


if __name__ == '__main__':
    t0 = time.time()
    if sys.argv[1] == 'prepare':
        import gwiki
        cs = open(nk.U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:3500]; gwiki.G.update(gwiki.load(sys.argv[2])); G = gwiki.G
        c = [gwiki.strokes(G.get(f'u{ord(q):04x}-g', G.get(f'u{ord(q):04x}', ''))) for q in cs]; c = [s for s in c if 3 <= len(s) <= 14]; s = [s for s in c if len(s) <= 6 and max(np.ptp(np.concatenate([q[3] for q in s]), 0)) > 100]
        pickle.dump((c, s), open(sys.argv[3], 'wb')); print(len(c), 'characters,', len(s), f'simple ones | {time.time() - t0:.0f}s'); sys.exit()
    arg = dict(each='135000', procs='110'); arg.update(a.split('=') for a in sys.argv[4:]); X0 = '/tmp/siclink260/'
    with get_context('spawn').Pool(int(arg['procs']), init, (sys.argv[2],)) as pool: R = pool.map(work, [(k, s, 250) for k in (1, 2, 3, 4) for s in range(int(arg['each']) // 250)], chunksize=1)
    X, code = np.concatenate([x for _, x in R]), np.concatenate([np.full(len(x), k) for k, x in R]); print(len(X), f'drawn | {time.time() - t0:.0f}s', flush=True)
    seen, keep, tr = set(), [], None
    for f in ('poolnk', 'poolbd', 'poolpr'):
        Y = np.load(X0 + f + '.npz')['images']; tr = Y[:2748] if tr is None else tr; seen |= {np.packbits(v).tobytes() for v in Y >= 128}
    for i, v in enumerate(X >= 128):
        h = np.packbits(v).tobytes()
        if h not in seen: seen.add(h); keep.append(i)
    X, code = X[keep], code[keep]; np.savez(sys.argv[3], images=np.concatenate([tr, X]), code=np.r_[np.zeros(len(tr), 'i8'), code])
    print('new pictures', {k: int((code == k).sum()) for k in (1, 2, 3, 4)}, 'ink', {k: round(float(np.mean(X[code == k][:20000] >= 128)), 3) for k in (1, 2, 3, 4)}, f'| {time.time() - t0:.0f}s')
