"""EXP258: where does the Task 3 decoder lose accuracy? Splits the hidden trials of the rehearsal by what is known around their true gap. usage: diag.py decode chain [mouse]"""
import sys
import numpy as np
from nce import OUT, Rec
from passchain import G, P
from groups2 import NS
name, chain = sys.argv[1:3]
J = np.load(OUT / f'joint_{chain}.npz'); nx = np.where(J['p'] > .5, J['j'], -1); pv = np.full_like(nx, -1)
for p in range(P):
    g = np.where(nx[p] >= 0)[0]; pv[p, nx[p, g]] = g
place = np.full((P, G), -1)                       # place of a character in its pass, runs joined end to end
for p in range(P):
    seen, k = set(), 0
    for c in list(np.where(pv[p] < 0)[0]) + list(range(G)):
        while c >= 0 and c not in seen: seen.add(c); place[p, c] = k; k += 1; c = nx[p, c]
hidden = lambda m, j: np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)])
for m in sys.argv[3:] or ('mice2', 'mice1'):
    ps = np.load(OUT / f'passes_{name}_{m}.npz'); rows = []
    for j in range(1, 5):
        h = hidden(m, j); R = np.load(OUT / f'ctx_{name}_{m}_{j}.npy', mmap_mode='r')[G:].astype('f4'); R /= R.sum(1, keepdims=True)
        post = ps[f'post{j}'].copy(); post[h, 3] = 0; f = post.max(1); known = f > .5         # [character, pass]: a known trial sits there
        open_ = 1 - post.sum(1).clip(0, 1)
        lab_pass = None
        for i, g in enumerate(h):
            p = int(np.argmax(open_[g] + 0)); q = np.sort(open_[g])[::-1]
            # two open passes for a hidden character: its own hidden trial and its Task 3 trial
            two = np.argsort(-open_[g])[:2]; nb = [[known[pv[t, g], t] if pv[t, g] >= 0 else False, known[nx[t, g], t] if nx[t, g] >= 0 else False] for t in two]
            best = int(R[i].argmax()); ob = 1 - post[best].sum(0).clip(0, 1); tb = int(ob.argmax())
            d = min(abs((t * G + place[t, g]) - (tb * G + place[tb, best])) for t in two)
            rows.append((j, best == g, R[i, g], R[i].max(), sum(map(sum, nb)), q[1], d, (R[i] > R[i, g]).sum()))
    r = np.array(rows, float); ok = r[:, 1] > 0
    print(f'{m}: right {ok.mean():.3f}, top 5 {np.mean(r[:, 7] < 5):.3f}, top 20 {np.mean(r[:, 7] < 20):.3f}, top 100 {np.mean(r[:, 7] < 100):.3f}')
    for k in range(5):
        s = r[:, 4] == k
        if s.sum() > 20: print(f'   {k} of 4 neighbours of the two open gaps known: {s.mean():.1%} of trials, right {ok[s].mean():.3f}, mean log2 {np.log2(r[s, 2] + 1e-9).mean() + np.log2(G):.2f} bits')
    for lo, hi in ((0, .9), (.9, .99), (.99, 1.01)):
        s = (r[:, 5] >= lo) & (r[:, 5] < hi); print(f'   certainty that both gaps are open {lo}-{hi}: {s.mean():.1%}, right {ok[s].mean() if s.any() else 0:.3f}')
    w = r[~ok, 6]; print('   wrong answers: distance in trials between the chosen and the true gap, share within 5, 20, 100, 500, 2748:', [round(float((w <= q).mean()), 3) for q in (5, 20, 100, 500, 2748)], 'chance about', [round(2 * q * 2 / (5 * G), 3) for q in (5, 20, 100, 500, 2748)])
