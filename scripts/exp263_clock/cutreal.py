"""EXP263: the shared-cut clue (cutclue.py, tested on hidden trials) on the real Task 3 trials: belief of a place x exp(weight x clue), weight 1 (best or level with the best on the rehearsals of both mice).
Only spike recordings and the recovered order enter; no row order, no sample numbers. Check without labels: at the places of very certain answers the clue must be positive, with the neighbour on the other side it must be near zero.
writes ctx_{out}_{mouse}_{1..4}.npy     usage: cutreal.py mouse decode out [weight=1]"""
import sys
import numpy as np
m, tag, out, G = sys.argv[1], sys.argv[2], sys.argv[3], 2748
LAM = float(sys.argv[4]) if len(sys.argv) > 4 else 1.
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
D = '/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/'
src = open('/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp263_clock/cutclue.py').read()
exec(src[src.index('J = np.load(R'):src.index('LAM = [0')].replace("'joint_g3r.npz'", "'joint_g3r.npz'"))       # the same functions as in the test: chains, load, sides, AT, prev
for j in range(1, 5):
    nm = f'{m}_{j}'
    z = np.load(R + f'gaps_{tag}_{nm}.npz')
    gap, p = z['gap'].astype(int), z['p'].astype('f8')
    C = np.load(R + f'ctx_{tag}_{nm}.npy').astype('f8')
    assert C.shape == (G, G) and gap.shape == (G, 160)
    t = np.load(D + f'test/task3/{m}/session{j}.npz')
    tp, s = t['trial_ptr'], t['spike_samples']
    Lt = 7499 - np.array([s[tp[i + 1] - 1] if tp[i + 1] > tp[i] else 0 for i in range(G)])
    at = AT[nm]
    sd = sides(('none', at))
    cg, pg = gap % G, gap // G
    k_ = lambda x: np.digitize(x, EDGE)
    say = ''
    for kind in ('other side', 'cut'):
        q = np.where((sd == 1) == (kind == 'cut'), prev, nx)
        q = np.where(sd >= 0, q, -1)
        pt = np.where(q >= 0, np.take_along_axis(at, q.clip(0), 1), -1)
        a, b = at[(at >= 0) & (pt >= 0)], pt[(at >= 0) & (pt >= 0)]
        T = np.zeros((len(EDGE) + 1,) * 2)
        np.add.at(T, (k_(a), k_(b)), 1)
        T = T + T.T
        E = T.sum(1, keepdims=True) @ T.sum(0, keepdims=True) / T.sum()
        T = np.log((T + 4 * E / E.max().clip(1) + 2) / (E + 4 * E / E.max().clip(1) + 2))
        u = pt[pg, cg]
        clue = np.where(u >= 0, T[k_(Lt)[:, None], k_(u)], 0.)
        sure = p.max(1) > .97
        i = np.flatnonzero(sure); w = p[i].argmax(1)
        el = np.ones((len(i), 160), bool); el[np.arange(len(i)), w] = False
        say += f'{kind}: at the places of {len(i)} certain answers {clue[i, w].mean() / np.log(2):+.3f} +- {clue[i, w].std() / np.log(2) / len(i)**.5:.3f} bits, elsewhere {clue[i][el].mean() / np.log(2):+.3f} | '
    n = p * np.exp(LAM * clue)
    n *= p.sum(1, keepdims=True) / n.sum(1, keepdims=True)
    N = C.copy()
    np.add.at(N, (np.repeat(np.arange(G), 160), cg.ravel()), (n - p).ravel())
    N = N.clip(0)
    N /= N.sum(1, keepdims=True)
    np.save(R + f'ctx_{out}_{nm}.npy', N.astype(np.load(R + f'ctx_{tag}_{nm}.npy', mmap_mode='r').dtype))
    print(f'{nm}: {say}answers changed {np.sum(N.argmax(1) != C.argmax(1))}, certainty {C.max(1).mean():.4f} -> {N.max(1).mean():.4f}, different characters {len(set(C.argmax(1)))} -> {len(set(N.argmax(1)))}', flush=True)
