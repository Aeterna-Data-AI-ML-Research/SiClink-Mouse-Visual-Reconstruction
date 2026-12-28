"""EXP266, diagnosis on the Mac (Task 4 beliefs, nothing fed back): do the 300 new shapes of a mouse share PARTS in a pattern (same left part with different right parts, same top with different bottoms)?
Per shape the believed average picture (samples of the belief, states file); per pair of shapes the correlation of the left halves, right halves, top halves, bottom halves. A pair "shares the left part" if the left halves agree (> hi)
while the right halves do not (< lo). Control: the same count for the believed pictures of ... the true pictures of 300 random light font characters blurred the same way is not at hand, so the control is the count with the
halves of one side shuffled between shapes (chance level) and the count for whole-picture twins.      usage: grid.py mouse [tag=r4]"""
import sys
import numpy as np
m = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else 'r4'
z = np.load(f'/tmp/siclink260/states_{tag}_{m}.npz'); im, ix = z['images'], z['idx']
A = np.stack([(im[r] >= 128).mean(0) for r in ix]).astype('f4')                     # believed average pictures, 300 x 64 x 64
def cor(X):
    X = X.reshape(len(X), -1); X = X - X.mean(1, keepdims=True); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9; return X @ X.T
parts = {'left': A[:, 8:56, 8:32], 'right': A[:, 8:56, 32:56], 'top': A[:, 8:32, 8:56], 'bottom': A[:, 32:56, 8:56]}
C = {k: cor(v) for k, v in parts.items()}; W = cor(A[:, 8:56, 8:56]); iu = np.triu_indices(len(A), 1)
print(f'{m} ({tag}): believed pictures, mean ink {A.mean():.3f}; correlation of whole pictures between shapes: median {np.median(W[iu]):.2f}, 99% {np.quantile(W[iu], .99):.2f}, twins (> .8): {(W[iu] > .8).sum()} pairs')
rng = np.random.default_rng(0)
for a, b in (('left', 'right'), ('right', 'left'), ('top', 'bottom'), ('bottom', 'top')):
    for hi, lo in ((.7, .3), (.8, .3), (.6, .2)):
        n = ((C[a][iu] > hi) & (C[b][iu] < lo)).sum(); deg = ((C[a] > hi) & (C[b] < lo) & ~np.eye(len(A), dtype=bool)).sum(1)
        # chance: how often is side a alike at all, times how often side b differs
        ex = (C[a][iu] > hi).mean() * (C[b][iu] < lo).mean() * len(iu[0])
        print(f'   same {a:6s} (> {hi}) but other {b:6s} (< {lo}): {n:5d} pairs of 44,850 ({n / 448.5:.2f}%), if the sides were unrelated {ex:.0f} | shapes with a partner {np.mean(deg > 0):.2f}, with 3 or more {np.mean(deg >= 3):.2f}, most {deg.max()}')
np.savez(f'/tmp/siclink262/grid_{tag}_{m}.npz', A=A, **{k: v for k, v in C.items()}, W=W)
