"""EXP263: both halves of a stretch between two rising edges are cut to the same length (catalog.json: rising_interval_halves_cap250_round_end). What is that worth for placing hidden trials?
Side of every place (first or second half) from the short pairs of known trials of all eight recordings, chain by chain with at most one flip (as flips.py).
Clue for hidden trial t at place i: log P(tail of t, tail of the partner trial) / (P P), tails = samples from the last spike to the end, in classes; table from known pairs of the same recording that contain no hidden trial.
Control: the same table built and read with the neighbour on the OTHER side (other stretch): that part is slow state, not the cut. Weight chosen on three recordings, judged on the fourth. Rehearsal with hidden labelled trials.
usage: cutclue.py mouse [tag=b21]"""
import sys
import numpy as np
m, tag, G = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'b21', 2748
R = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp256_order_v2/'
J = np.load(R + 'joint_g3r.npz')
names = [str(x) for x in J['names']]
nx = np.where(J['p'] > .5, J['j'], -1)
EDGE = np.array([10, 25, 45, 65, 79, 82, 90, 110, 160, 220, 400])
chains = []
for p in range(5):
    hp = np.zeros(G, bool); hp[nx[p][nx[p] >= 0]] = True
    for c0 in np.flatnonzero(~hp):
        q, c = [], c0
        while c >= 0 and len(q) < G:
            q.append(c); c = nx[p, c]
        if len(q) >= 20:
            chains.append((p, np.array(q)))


def load(nm, hide=None):
    """-> tail class and tail of the known trial at every place (-1 = none), tails of all trials by character and repeat"""
    a, ses = nm.split('_')
    z = np.load(f'/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/{a}/session{ses}.npz')
    tp, s, tg = z['trial_ptr'], z['spike_samples'], z['target']
    n = len(tp) - 1
    L = 7499 - np.array([s[tp[i + 1] - 1] if tp[i + 1] > tp[i] else 0 for i in range(n)])
    post = J['post'][names.index(nm)].copy()
    o = np.argsort(tg, kind='stable').reshape(G, 4)
    ps, sure = post.argmax(2), post.max(2) > .9
    if hide is not None:
        sure[hide, 3] = False
    at = np.full((5, G), -1)
    for k in range(4):
        c = np.flatnonzero(sure[:, k])
        at[ps[c, k], c] = L[o[c, k]]
    return at, L[o], post


def sides(skip):
    """side of every place: 0 first half, 1 second half, -1 unknown; from the pairs of all recordings (hidden trials of the judged recording left out)"""
    out = np.full((5, G), -1)
    for p, q in chains:
        pos = []
        for nm, at in AT.items():
            t = (at if nm != skip[0] else skip[1])[p, q]
            pos.append(np.flatnonzero((t[:-1] >= 79) & (t[1:] >= 79)))
        pos = np.sort(np.concatenate(pos))
        if len(pos) < 8:
            continue
        side = pos % 2
        cs = np.r_[0, np.cumsum(side)]
        best = (max(cs[-1], len(side) - cs[-1]), 0, int(side.mean() > .5), int(side.mean() > .5))
        for k in range(1, len(side)):
            for a in (0, 1):
                v = (cs[k] if a else k - cs[k]) + ((len(side) - k) - (cs[-1] - cs[k]) if a else cs[-1] - cs[k])
                if v > best[0] + 3:
                    best = (v, k, a, 1 - a)
        v, k, a, b = best
        if v / len(pos) < .72:
            continue
        i = np.arange(len(q))
        first = np.where(i <= (pos[k - 1] if k else -1), a, b)             # parity of the first halves
        s = (i % 2 != first).astype(int)
        if k:
            s[max(pos[k - 1], 0):pos[k] + 2] = -1
        out[p, q] = s
    return out


AT = {nm: load(nm)[0] for nm in names}
prev = np.full((5, G), -1)
for p in range(5):
    c = np.flatnonzero(nx[p] >= 0)
    prev[p, nx[p][c]] = c
LAM = [0, .3, .6, 1, 1.5]
res, info = {'cut': [], 'other side': []}, []
for j in range(1, 5):
    nm = f'{m}_{j}'
    z = np.load(R + f'gaps_{tag}_{m}_{j}.npz')
    gap, pr = z['gap'].astype(int)[G:], z['p'].astype('f8')[G:]
    n = len(gap)
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:n])
    at, L4, post = load(nm, hide=h)
    sd = sides((nm, at))
    base = np.log(pr / pr.sum(1, keepdims=True) + 1e-12)
    Lt = L4[h, 3]
    k_ = lambda x: np.digitize(x, EDGE)
    cg, pg = gap % G, gap // G
    true = (cg == h[:, None]) & (pg == post[h, 3].argmax(1)[:, None])
    say = f'{nm}: side known for {(sd >= 0).mean():.2f} of the places, tails of 79 or more: {(at[at >= 0] >= 79).mean():.3f}'
    for kind in res:
        # partner place: second half -> the place before; first half -> the place after; 'other side' the opposite
        q = np.where((sd == 1) == (kind == 'cut'), prev, nx)
        q = np.where(sd >= 0, q, -1)
        pt = np.where(q >= 0, np.take_along_axis(at, q.clip(0), 1), -1)      # tail of the partner trial at every place
        a, b = at[(at >= 0) & (pt >= 0)], pt[(at >= 0) & (pt >= 0)]
        C = np.zeros((len(EDGE) + 1,) * 2)
        np.add.at(C, (k_(a), k_(b)), 1)
        C = C + C.T
        r, c = C.sum(1, keepdims=True), C.sum(0, keepdims=True)
        E = r @ c / C.sum()
        T = np.log((C + 4 * E / E.max().clip(1) + 2) / (E + 4 * E / E.max().clip(1) + 2))
        u = pt[pg, cg]
        clue = np.where(u >= 0, T[k_(Lt)[:, None], k_(u)], 0.)
        res[kind].append([np.mean(cg[np.arange(n), (base + l * clue).argmax(1)] == h) for l in LAM])
        ok = true.any(1)
        lw = lambda l: np.log(np.exp(l - l.max(1, keepdims=True)) / np.exp(l - l.max(1, keepdims=True)).sum(1, keepdims=True))
        bits = [np.mean(lw(base + l * clue)[ok][true[ok]]) / np.log(2) for l in LAM]
        say += f' | {kind}: information in the table {(C / C.sum() * np.log2((C + 1e-9) / (E + 1e-9))).sum():.3f} bits per pair, clue at the true place {clue[ok][true[ok]].mean() / np.log(2):+.3f} bits, elsewhere {clue[~true].mean() / np.log(2):+.3f}; belief in the truth, bits by weight ' + ' '.join(f'{x:+.3f}' for x in bits)
    print(say, flush=True)
for kind, v in res.items():
    O = np.array(v)
    fair = [(O[j, O[[i for i in range(4) if i != j]].mean(0).argmax()], O[j, 0]) for j in range(4)]
    print(f'{m} {kind}: named right by weight ' + ' '.join(f'{l}: {x:.4f}' for l, x in zip(LAM, O.mean(0))) + f' | weight from the other three: {np.mean([f[0] for f in fair]):.4f} against {np.mean([f[1] for f in fair]):.4f}')
