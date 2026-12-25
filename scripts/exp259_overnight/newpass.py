"""EXP259: the pass of every known trial, judged again by the networks (known_*.npz of arnet4b.py known=1).
Score of a trial at a place = a * log(old belief) + c * mean over networks of the log likelihood (minus `bias` nats where the network was trained on this trial at this place).
All ways to put the known trials of a character into different passes are added up exactly.
Check: the true pass of a hidden trial (known from the full run, never used here) has to come out as free.
usage: newpass.py mouse tag[,tag...] [halves=h0a+h1a,hr0a+hr1a] [save=NAME a= c= bias=]      save: passes_{NAME}_{mouse}.npz"""
import itertools
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
from nce import OUT
G, P = 2748, 5
m = sys.argv[1]
tags = [t for t in sys.argv[2].split(',') if t != '-']
opt = dict(halves='', save='', a='', c='', bias='4', old='n1h', truth='r3')
opt.update(q.split('=') for q in sys.argv[3:])
O, T = np.load(OUT / f"passes_{opt['old']}_{m}.npz"), np.load(OUT / f"passes_{opt['truth']}_{m}.npz")
PM = np.array(list(itertools.permutations(range(P), 4)))
SETS = [(p,) for p in range(P)] + list(itertools.combinations(range(P), 2))          # free places of a character: one, or two if one of its trials is hidden
C4 = 4 * np.arange(G)[:, None] + np.arange(4)


def scores(j, bias):
    """mean log likelihood over the networks [character, repeat, pass], relative to the best place; NaN for hidden trials"""
    S = []
    for t in tags:
        z = np.load(OUT / f'known_{t}_{m}.npz')
        L, at = z[f'll{j}'].astype('f8'), z[f'at{j}'].reshape(P, G)
        seen = (at.T[:, None, :] == C4[..., None]) & ~z[f'unseen{j}'][..., None]
        S.append(L - bias * seen)
    for pair in [q for q in opt['halves'].split(',') if q]:
        z = [np.load(OUT / f'known_{t}_{m}.npz') for t in pair.split('+')]
        coin = np.random.default_rng(100 + j - 1).random(5 * G)[:4 * G].reshape(G, 4) < .5          # as in arnet4: True = belongs to half 1
        placed = (z[0][f'at{j}'].reshape(P, G).T[:, None, :] == C4[..., None]).any(2)
        L0, L1 = z[0][f'll{j}'].astype('f8'), z[1][f'll{j}'].astype('f8')
        # a trial is judged by the network of the other half; one that was in neither training set by both
        S.append(np.where(placed[..., None], np.where(coin[..., None], L0, L1), (L0 + L1) / 2))
    S = np.mean(S, 0)
    return S - np.nanmax(S, 2, keepdims=True)


def solve(j, a, c, S):
    old = O[f'post{j}'].astype('f8')
    hid = ~np.isfinite(S[..., 0])
    X = a * np.log(old.clip(1e-4)) + c * np.where(hid[..., None], 0, S)
    X[hid] = 0
    s = sum(X[:, k][:, PM[:, k]] for k in range(4))
    hd = hid.any(1)
    s = np.exp(s - s.max(1, keepdims=True))
    s /= s.sum(1, keepdims=True)
    new = np.stack([np.stack([s[:, PM[:, k] == p].sum(1) for p in range(P)], 1) for k in range(4)], 1)
    new[hid] = 0
    free = np.zeros((G, len(SETS)))
    for q, S_ in enumerate(SETS):
        if len(S_) == 1:                                       # all four trials known
            free[~hd, q] = s[~hd][:, ~(PM == S_[0]).any(1)].sum(1)
        else:                                                  # the fourth trial is hidden: its place in PM and the empty one are both free
            e = 10 - PM.sum(1)
            free[hd, q] = s[hd][:, ((PM[:, 3] == S_[0]) & (e == S_[1])) | ((PM[:, 3] == S_[1]) & (e == S_[0]))].sum(1)
    assert np.allclose(free.sum(1), 1)
    solve.free = free
    return new


def judge(j, new):
    """belief that the true place of every hidden trial is free (sure ones of the full run only)"""
    h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
    t = T[f'post{j}'][h, 3]
    free = 1 - new[h, :3].sum(1)
    ok = t.max(1) > .9
    return free[np.arange(len(h)), t.argmax(1)][ok]


def line(name, f, extra=''):
    f = np.concatenate(f)
    print(f'{name:34s} true place free: mean belief {f.mean():.4f}, log2 {np.log2(f.clip(1e-3)).mean():.4f}; below .3: {(f < .3).mean():.4f}, .3-.7: {((f >= .3) & (f < .7)).mean():.4f}, .7-.95: {((f >= .7) & (f < .95)).mean():.4f}{extra}', flush=True)


if opt['old'] == 'n1h':
    line(f'{m} now', [judge(j, O[f'post{j}'].astype('f8') * (np.arange(4) < 4)[None, :, None]) for j in range(1, 5)])
if opt['save'] and opt['a'] == 'auto':                       # two strengths, chosen by the belief in the true places of the hidden trials
    S = {j: scores(j, float(opt['bias'])) for j in range(1, 5)}
    r = max((float(np.log2(np.concatenate([judge(j, solve(j, a, c, S[j])) for j in S]).clip(1e-3)).mean()), a, c) for a in (0, .3, .5, .7, 1) for c in (.15, .3, .5, .7, 1))
    opt['a'], opt['c'] = r[1:]
    print('chosen: old belief', r[1], 'networks', r[2], 'log2', round(r[0], 4))
if not opt['save']:
    for bias in ((0., 4., 8.) if tags else (0.,)):
        S = {j: scores(j, bias) for j in range(1, 5)}
        for a, c in ((0, .5), (0, 1), (.3, .5), (.5, .5), (.7, .7), (1, .3), (1, .6), (1, 1)):
            new = {j: solve(j, a, c, S[j]) for j in S}
            mv = np.mean([(new[j].argmax(2) != O[f'post{j}'].argmax(2))[np.isfinite(S[j][..., 0])].mean() for j in S])
            sure = np.mean([new[j].max(2)[np.isfinite(S[j][..., 0])].mean() for j in S])
            line(f'bias {bias:.0f}, old {a}, networks {c}', [judge(j, new[j]) for j in S], f' | moved {mv:.4f}, certainty {sure:.4f}')
else:
    new = {}
    for j in range(1, 5):
        new[f'post{j}'] = solve(j, float(opt['a']), float(opt['c']), scores(j, float(opt['bias']))).astype('f4')
        new[f'free{j}'] = solve.free.astype('f4')
    np.savez(OUT / f"passes_{opt['save']}_{m}.npz", **new)
    if opt['old'] == 'n1h':
        line('saved ' + opt['save'], [judge(j, new[f'post{j}']) for j in range(1, 5)])
