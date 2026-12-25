"""EXP256: expected leaderboard change. Task 2 mouse 1: v10 answers scored against the order solution (OCF table); Task 3: rehearsal on hidden trials."""
import numpy as np
from nce import OUT
G = 2748; X2 = OUT.parent / 'exp252_neuroclip_t3'; U = np.load(X2 / 'table2.npy').astype('f4')
pix = (np.load('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/pictures.npz')['images'] >= 128).astype('u1'); key = {q.tobytes(): i for i, q in enumerate(pix)}
v = np.array([key[(x >= 128).astype('u1').tobytes()] for x in np.load(X2 / 'v10_t1t2.npz')['task2_mice1_session5']]); R = np.load(OUT / 'groups_mice1_5.npz')['R'].astype('f4'); R /= R.sum(1, keepdims=True); t = R.argmax(1)
a, b = float(U[v, t].mean()), float((R * U[t]).sum(1).mean()); print('Task 2 mouse 1: v10 %.1f -> order solution %.1f (expected under its own certainty)' % (a, b))
d2 = (b - a) / 2; d3 = 61.7 - 26.3; print('Task 2 mean +%.1f, Task 3 mean +%.1f -> leaderboard 63.18 + %.1f + %.1f = %.1f' % (d2, d3, d2 / 3, d3 / 3, 63.18 + (d2 + d3) / 3))
wrong = float(U[v[v != t], t[v != t]].mean()); print('a wrong v10 answer still scores', round(wrong, 1))
for acc in (.42, .48, .55): s = acc * 100 + (1 - acc) * wrong; print('mouse 2: if v10 is right in %.0f%%: v10 %.1f; solving it adds %.1f to the leaderboard' % (acc * 100, s, (99.5 - s) / 6))
