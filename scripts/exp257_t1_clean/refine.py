"""EXP257, second step: adds what the other three sessions of the same mouse say about a group. The map from three sessions to the fourth is learned on the
2,748 training characters (EXP254 xday2.Map), its temperature on 340 of them that the map has not seen. Then the 40 unknown characters are chosen again.

  gallery.py's options, plus from=NAME (npz of gallery.py) and out=NAME"""
import sys, time
import numpy as np
from gallery import *
import gallery as g_
sys.path.insert(0, str(R / 'scripts/exp254_t1_cross_session'))
from xday2 import Map
D54 = R / 'runs/exp254_t1_cross_session'
arg.setdefault('pool', '1')


def maps(m, lam=2., K=40):
    """per session: function (labels of the four sessions, gallery) -> tempered LL [340 groups, 340 characters]"""
    f = OUT / f'xmap_{m}.npz'
    z = np.load(D54 / f'data_{m}.npz')
    tr, t1 = z['train'].astype('f4'), z['t1'].mean(2)
    val = np.random.default_rng(0).permutation(2748)[:340]
    fit = np.setdiff1d(np.arange(2748), val)
    M_, T_ = [], []
    for s in range(4):
        q = Map(tr, s, fit).fit(lam, K)
        L = q.ll(tr[s][val].mean(1), [tr[k][val].mean(1) for k in q.o], 4)
        L, (sc, t) = temper(L, np.arange(340), np.ones(340, bool))
        del q.x, q.y
        M_.append(q)
        T_.append(t)
        say(f'{m} session {s+1}: map on unseen training characters: one to one right {(lsa(-L)[1] == np.arange(340)).mean():.3f}, temperature {t:.3f}')
    return M_, T_, t1


def cross(mp, lab4, gal):
    M_, T_, t1 = mp
    pos = {c: k for k, c in enumerate(gal)}
    T = np.zeros_like(t1)
    for s in range(4):
        T[s][[pos[c] for c in lab4[s]]] = t1[s]
    out = []
    for q, t in zip(M_, T_):
        L = q.ll(t1[q.s], [T[k] for k in q.o], 20, center=True)
        out.append(t * (L - L.max(1, keepdims=True)))
    return out


if __name__ == '__main__':
    z = np.load(OUT / f"{arg['from']}.npz")
    gal, lab = z['gal'], list(z['lab'])
    assert set(z['hidden']) == set(hidden)
    REC = [(m, s) for m in M for s in range(4)]
    data = [recording(m, s) for m, s in REC]
    mp = {m: maps(m) for m in M}
    w = [np.isin(l, known).astype(float) for l in lab]
    for it in range(int(arg.get('rounds', 8))):
        LL = []
        for r, v in enumerate(data):
            A, _ = temper(diag_ll(*v[0], lab[r], w[r]), lab[r], w[r] > .5)
            B, _ = temper(full_ll(*v[1], lab[r], w[r]), lab[r], w[r] > .5)
            LL.append(temper(A + B, lab[r], w[r] > .5)[0])
        X = cross(mp['mice1'], lab[:4], gal) + cross(mp['mice2'], lab[4:], gal)
        J = [L[:, gal] + x for L, x in zip(LL, X)]
        old = np.stack(lab)
        enc = [one_to_one(L, gal) for L in LL]
        lab = [gal[lsa(-j)[1]] for j in J]
        move = (np.stack(lab) != old).mean(1)
        P = [soft(j, np.arange(340)) for j in J]
        w = [np.where(np.isin(l, known), p.max(1), .5 * p.max(1)) for l, p in zip(lab, P)]
        pick = gal[len(known):]
        T = pooled(data, lab, w, pick)
        i, j = lsa(-T[:, rare])
        new = rare[j]
        ch_ = int((new != pick).sum())
        re = dict(zip(pick, new))
        lab = [np.array([re.get(c, c) for c in l]) for l in lab]
        gal = np.r_[known, new]
        say(f'round {it}: groups moved {np.round(move, 3).tolist()}, characters replaced {ch_}, certainty {np.round([p.max(1).mean() for p in P], 3).tolist()}, encoders alone agree {np.mean([(a == b).mean() for a, b in zip(enc, lab)]):.3f}',
            f'hidden found {len(set(new) & set(hidden))} of {HIDE}' if HIDE else ''.join(ch[c] for c in sorted(new)))
        if it and move.max() == 0 and ch_ == 0: break
    lead = lead_of(T, rare, new)
    say('lead over best rival', ' '.join(f'{ch[c]}{x:.0f}' for c, x in sorted(zip(new, lead), key=lambda q: q[1])))
    np.savez(OUT / f"{arg['out']}.npz", gal=gal, lab=np.stack(lab), post=np.stack(P).astype('f4'), lead=lead, T=T, rare=rare, hidden=hidden, enc=np.stack(enc))
