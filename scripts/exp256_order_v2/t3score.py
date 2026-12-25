"""EXP256: Task 3 score of the rehearsal's hidden trials (OCF table glyph x glyph): most likely character and best expected score, by recording, against the decoder alone"""
import sys, numpy as np
from nce import OUT; X2 = OUT.parent / 'exp252_neuroclip_t3'; G = 2748; U = np.load(X2 / 'table2.npy').astype('f4'); print('table', U.shape, 'diagonal', U.diagonal().mean(), 'off', U[0, 1:].mean())
for name in sys.argv[1:]:
    A = []
    for m in ('mice1', 'mice2'):
        for j in range(1, 5):
            h = np.sort(np.random.default_rng(10 * int(m[-1]) + j).permutation(G)[:int(.2 * G)]); R = np.load(OUT / f'ctx_{name}_{m}_{j}.npy').astype('f4')[G:]; D = np.load(X2 / f'post_f_all3_{m}_{j-1}.npy').astype('f4')[h]; f = lambda R: (U[R.argmax(1), h].mean() , U[(R @ U.T).argmax(1), h].mean() , (R @ U.T).max(1).mean()); A.append(f(R / R.sum(1, keepdims=True)) + f(D)[1:2]); print(name, m, j, 'OCF: top character %.1f, best expected %.1f (claimed %.1f) | decoder alone %.1f' % A[-1])
    A = np.array(A); print(name, 'mouse 1 %.2f mouse 2 %.2f all %.2f | decoder alone %.2f' % (A[:4, 1].mean(), A[4:, 1].mean(), A[:, 1].mean(), A[:, 3].mean()))
