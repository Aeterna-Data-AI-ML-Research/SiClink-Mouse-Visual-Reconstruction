"""EXP257: Task 1 without any outside answer. Finds which characters the 340 unseen ones are, and which group of 20 trials shows which one.

Inputs: the Task 1 recordings, our own CrossMouse and NeuroCLIP weights (seed 0, trained on the labelled trials of the 2,748 training characters only) and
1,714 characters rendered from an open-licence font (EXP227): the 300 characters of the first 3,048 of the Level-1 table that are missing from the training set, and
1,414 rarer two-part characters. v10 answers and forum lists are not read here.

Model: every recording shows the same 340 characters once: the 300 plus 40 unknown ones. Alternate between (a) which group shows which character, one to one, per
recording, (b) response model (gain, offset, error per feature) fitted on the current answers for other characters (5 folds), (c) which 40 candidates fit the pooled groups best.

  gallery.py [hide=0] [seed=0] [out=NAME]     hide=40: control, 40 of the 300 are moved among the unknown candidates and must be found again (80 unknown in total)"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment as lsa
R = Path(__file__).resolve().parents[2]
SRC, OUT = R / 'runs/exp255_t1_gallery', R / 'runs/exp257_t1_clean'
P227 = R.parent / 'Untitled/runs/exp227_cleanroom_t1'
M = ('mice1', 'mice2')
arg = dict(a.split('=') for a in sys.argv[1:])
HIDE, SEED = int(arg.get('hide', 0)), int(arg.get('seed', 0))
t0 = time.time()
say = lambda *a: print(*a, f'| {time.time()-t0:.0f}s', flush=True)

d = json.loads((P227 / 'pool.json').read_text())
ch, im = d['sure'] + d['rare'], np.load(P227 / 'first.npy')
C = len(ch)
rng = np.random.default_rng(SEED)
hidden = np.sort(rng.permutation(300)[:HIDE])
known = np.setdiff1d(np.arange(300), hidden)
rare = np.r_[hidden, 300:C]
K = 40 + HIDE
fold = rng.integers(0, 5, 340)      # folds of groups; a group is scored by a fit that has not seen it


def recording(m, s, half=None):
    """the two views of one recording: responses [340, D] and predictions [1714, D], both in axes where the trial noise is white"""
    x = np.load(SRC / f'trials_{m}.npz', mmap_mode='r')['x'][s]
    r = (x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1])
    c = r.T @ r / (340 * 19)
    c = .6 * c + .4 * np.diag(np.diag(c))
    ev, V = np.linalg.eigh(c)
    W = V / np.sqrt(ev)
    z = np.load(SRC / f'nc_{m}.npz')
    return [((x.mean(1)) @ W, np.load(SRC / 'pred_0.npz')[m][s] @ W), (z['zn'][s].astype('f8'), z['zv'][s].astype('f8'))]


def gauss(a, b):
    return -.5 * ((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T)


def diag_ll(y, q, lab, w):
    """LL [340, C] with gain, offset and error variance per feature; lab: current character of each group, w: weight of the group in the fit"""
    L = np.zeros((340, C))
    for f in range(5):
        tr, te = np.flatnonzero((fold != f) & (w > 0)), np.flatnonzero(fold == f)
        a, b, u = q[lab[tr]], y[tr], w[tr][:, None] / w[tr].sum()
        ma, mb = (u * a).sum(0), (u * b).sum(0)
        g = np.clip((u * (a - ma) * (b - mb)).sum(0) / ((u * (a - ma) ** 2).sum(0) + 1e-3), 0, 3)
        e = (u * (b - mb - g * (a - ma)) ** 2).sum(0) + .01
        L[te] = gauss((y[te] - mb) / np.sqrt(e), g * (q - ma) / np.sqrt(e))
    return L


def full_ll(y, q, lab, w):
    """same for the NeuroCLIP embedding: one gain, full error covariance"""
    L = np.zeros((340, C))
    for f in range(5):
        tr, te = np.flatnonzero((fold != f) & (w > 0)), np.flatnonzero(fold == f)
        u = w[tr][:, None] / w[tr].sum()
        ma, mb = (u * q[lab[tr]]).sum(0), (u * y[tr]).sum(0)
        a, b = q[lab[tr]] - ma, y[tr] - mb
        g = (u * a * b).sum() / (u * a * a).sum()
        r = (b - g * a) * np.sqrt(u)
        c = r.T @ r
        c = .7 * c + .3 * np.eye(len(c)) * np.trace(c) / len(c)
        k = np.linalg.cholesky(np.linalg.inv(c))
        L[te] = gauss((y[te] - mb) @ k, g * (q - ma) @ k)
    return L


def start_ll(y, q):
    a = y - y.mean(0)
    b = q - q[known].mean(0)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def temper(L, lab, ok):
    """scale of a log-likelihood: best multinomial fit on groups with a trusted answer"""
    L = L - L.max(1, keepdims=True)
    i = np.flatnonzero(ok)
    best = max((np.mean(t * L[i, lab[i]] - np.log(np.exp(t * L[i]).sum(1))), t) for t in np.geomspace(.01, 2, 24))
    return best[1] * L, best


def one_to_one(L, gal):
    """groups to the 340 characters of the gallery"""
    i, j = lsa(-L[:, gal])
    return gal[j]


def soft(L, gal, it=60):
    P = L[:, gal] - L[:, gal].max(1, keepdims=True)
    P = np.exp(np.maximum(P, -60))
    for _ in range(it):
        P /= P.sum(0, keepdims=True)
        P /= P.sum(1, keepdims=True)
    return P


def pooled(data, lab, w, pick, sharp=1.):
    """evidence [K, C] for the unknown characters from groups averaged over the four sessions of each mouse. Errors of the prediction are shared by the sessions, so the
    error covariance is fitted on the averaged known characters (5 folds give an honest scale)."""
    T = 0
    allc = np.r_[known, pick]
    for a in (0, 4):
        for v in (0, 1):
            Y, Q = [], []
            for r in range(a, a + 4):
                y, q = data[r][v]
                at = np.array([np.flatnonzero(lab[r] == c)[0] for c in allc])
                Y.append(y[at] - y[at[:len(known)]].mean(0))
                Q.append(q - q[known].mean(0))
            if v:      # embeddings share axes between sessions
                Y, Q = np.mean(Y, 0), np.mean(Q, 0)
            else:      # whitened axes differ by session: keep them side by side, reduced to the directions the predictions use
                if a not in AXES:
                    q = np.concatenate(Q, 1)
                    ev, V = np.linalg.eigh(q @ q.T)
                    V = (V[:, ::-1][:, :RANK] / np.sqrt(ev[::-1][:RANK])).T @ q
                    AXES[a] = V, q @ V.T
                Y, Q = np.concatenate(Y, 1) @ AXES[a][0].T, AXES[a][1]
            n = len(known)
            g = (Y[:n] * Q[known]).mean(0) / (Q[known] ** 2).mean(0) if v == 0 else np.full(Y.shape[1], (Y[:n] * Q[known]).sum() / (Q[known] ** 2).sum())
            e = Y[:n] - g * Q[known]
            c = e.T @ e / n
            c = (1 - SHR) * c + SHR * np.diag(np.diag(c)) + 1e-6 * np.eye(len(c)) * np.trace(c) / len(c)
            k = np.linalg.cholesky(np.linalg.inv(c))
            f = np.arange(n) % 5
            L = gauss(Y @ k, (g * Q) @ k)
            for h in range(5):          # known characters: scored without themselves, only to set the temperature
                tr, te = f != h, f == h
                e = Y[:n][tr] - g * Q[known[tr]]
                c = e.T @ e / tr.sum()
                c = (1 - SHR) * c + SHR * np.diag(np.diag(c)) + 1e-6 * np.eye(len(c)) * np.trace(c) / len(c)
                k = np.linalg.cholesky(np.linalg.inv(c))
                L[:n][te] = gauss(Y[:n][te] @ k, (g * Q) @ k)
            L -= L.max(1, keepdims=True)
            fit = max((np.mean(t * L[np.arange(n), known] - np.log(np.exp(t * L[:n]).sum(1))), t) for t in np.geomspace(.003, 2, 30))
            FIT.append((round(fit[0], 2), round(float((L[:n].argmax(1) == known).mean()), 3)))
            T = T + fit[1] * L[n:]
    return T


def lead_of(T, rare, new):
    j = np.array([np.flatnonzero(rare == c)[0] for c in new])
    return np.array([T[k, new[k]] - np.delete(T[k, rare], j[k]).max() for k in range(len(new))])


POOL, RANK, SHR, FIT, AXES = int(arg.get('pool', 0)), int(arg.get('rank', 200)), float(arg.get('shr', .5)), [], {}


if __name__ == '__main__':
    REC = [(m, s) for m in M for s in range(4)]
    data = [recording(m, s) for m, s in REC]
    say('loaded', len(REC), 'recordings', [d_[0][0].shape[1] for d_ in data])
    # start: correlation, known characters must all appear, the rest of the groups choose freely among the rare ones
    LL = []
    for v in data:
        S = sum((lambda s_: (s_ - s_.mean()) / s_.std())(start_ll(y, q)) for y, q in v)
        LL.append(4 * S)
    lab, w = [], []
    for L in LL:
        i, j = lsa(-np.c_[L[:, known], np.repeat(L[:, rare].max(1)[:, None] - 0., K, 1)])   # K free places
        l = np.where(j < len(known), known[np.minimum(j, len(known) - 1)], rare[L[:, rare].argmax(1)])
        lab.append(l)
        w.append((j < len(known)).astype(float))
    hist = []
    gal = None
    for it in range(int(arg.get('rounds', 14))):
        LL = []
        info = []
        for r, v in enumerate(data):
            A, ta = temper(diag_ll(*v[0], lab[r], w[r]), lab[r], w[r] > .5)
            B, tb = temper(full_ll(*v[1], lab[r], w[r]), lab[r], w[r] > .5)
            L, tc = temper(A + B, lab[r], w[r] > .5)
            LL.append(L)
            info.append(tc[0])
        if gal is None or it < 4:
            # which groups are unknown ones, and which rare candidate collects the most evidence over recordings
            E = np.zeros(C)
            for L in LL:
                i, j = lsa(-np.c_[L[:, known], np.repeat(np.log(np.exp(L[:, rare]).mean(1))[:, None], K, 1)])
                free = np.flatnonzero(j >= len(known))
                p = np.exp(L[np.ix_(free, rare)] - np.logaddexp.reduce(L[np.ix_(free, rare)], 1)[:, None])
                E[rare] += np.log(1e-3 + p.max(0))
            pick = rare[np.argsort(-E[rare])[:K]]
        gal = np.r_[known, pick]
        lab = [one_to_one(L, gal) for L in LL]
        # pooled evidence of the K unknown characters over all recordings
        T = sum(L[np.array([np.flatnonzero(l == g)[0] for g in pick])] for l, L in zip(lab, LL))
        if POOL and it >= 1:
            FIT.clear()
            T = pooled(data, lab, w, pick) + (T if POOL == 2 else 0)
        i, j = lsa(-T[:, rare])
        new = rare[j]
        changed = int((new != pick).sum())
        remap = dict(zip(pick, new))
        lab = [np.array([remap.get(c, c) for c in l]) for l in lab]
        P = [soft(L, np.r_[known, new]) for L in LL]
        w = [np.where(np.isin(l, known), p.max(1), .5 * p.max(1)) for l, p in zip(lab, P)]
        pick, gal = new, np.r_[known, new]
        total = sum(L[np.arange(340), l].sum() for l, L in zip(lab, LL))
        found = len(set(pick) & set(hidden))
        say(f'round {it}: changed {changed}, fit {np.mean(info):.3f}, total {total:.1f}, certainty {np.mean([p.max(1).mean() for p in P]):.3f}', (FIT if POOL else ''), f'hidden found {found} of {HIDE}' if HIDE else ''.join(ch[c] for c in sorted(pick)))
        if it >= 5 and changed == 0 and hist and abs(hist[-1] - total) < 1e-3: break
        hist.append(total)
    if int(arg.get('swap', 0)):
        # total one-to-one score over the eight recordings; try to replace every unknown character by the likeliest outsiders
        val = lambda g: sum(L[np.ix_(*(lambda ij: (ij[0], g[ij[1]]))(lsa(-L[:, g])))].trace() if False else (lambda i, j: L[i, g[j]].sum())(*lsa(-L[:, g])) for L in LL)
        now, moved = val(gal), 0
        for sweep in range(3):
            done = 0
            out = np.setdiff1d(rare, gal)
            free = [np.flatnonzero(p.max(1) < .97) for p in P]
            hope = sum(np.max(L[np.ix_(f, out)] - L[f].max(1, keepdims=True), 0) if len(f) else -20 for f, L in zip(free, LL))
            cand = out[np.argsort(-hope)[:15]]
            weak = [k for k in np.argsort(lead_of(T, rare, gal[len(known):]))[:15]]
            for c in cand:
                tries = []
                for k in weak:
                    g = gal.copy()
                    g[len(known) + k] = c
                    if (gal == c).any(): continue
                    tries.append((val(g), k))
                if tries and max(tries)[0] > now + .5:
                    now, k = max(tries)
                    gal[len(known) + k] = c
                    done += 1
            moved += done
            if not done: break
        new = gal[len(known):]
        lab = [one_to_one(L, gal) for L in LL]
        P = [soft(L, gal) for L in LL]
        T = pooled(data, lab, w, new)
        j = np.array([np.flatnonzero(rare == c)[0] for c in new])
        say(f'swap search: {moved} replaced, total {now:.1f}', f'hidden found {len(set(new) & set(hidden))} of {HIDE}' if HIDE else ''.join(ch[c] for c in sorted(new)))
        pick = new
    lead = np.array([T[k, new[k]] - np.delete(T[k, rare], j[k]).max() for k in range(K)])
    say('lead of each unknown character over its best rival', ' '.join(f'{ch[c]}{x:.0f}' for c, x in sorted(zip(new, lead), key=lambda q: q[1])))
    np.savez(OUT / f"{arg.get('out', f'gallery_h{HIDE}_s{SEED}')}.npz", gal=gal, lab=np.stack(lab), LL=np.stack([L[:, gal] for L in LL]).astype('f4'), pick=pick, lead=lead, hidden=hidden, total=total)
