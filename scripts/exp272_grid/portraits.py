"""EXP272: family portraits. A plain linear reader (ridge from the mean response of session 6 to a blurred 32 x 32 picture, fitted on the 2,748 training characters, 10-fold check) is applied to
the 300 new shapes; the shapes are grouped by their responses (k-means, as grid.py) and the read pictures of a group are averaged. What a group shares (a frame, a line, a left part) stays sharp
in the average, what differs blurs. No candidate pictures, no response model. Control row: groups of 300 random training characters, read out of fold, next to the average of their TRUE pictures.
Uses the unlabelled Task 4 test recordings (hosts' FAQ of Dec 28). This computer only.      usage: portraits.py mouse [k=24]"""
import sys
import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageDraw
m = sys.argv[1]; K = int(dict(a.split('=') for a in sys.argv[2:]).get('k', 24)); rng = np.random.default_rng(0)
z = np.load(f'/tmp/siclink260/f_{m}_6.npz'); tr, te = z['tr'].astype('f8'), z['te'].astype('f8'); sd = tr.reshape(-1, tr.shape[-1]).std(0) + 1e-6
pic = np.load('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/pictures.npz')['images'].astype('f8') / 255
Y = nd.gaussian_filter(pic, (0, 1.2, 1.2))[:, ::2, ::2].reshape(len(pic), -1); X = tr.mean(1) / sd; Xn = te.mean(1) / sd; mx, my = X.mean(0), Y.mean(0)
U, S, Vt = np.linalg.svd(X - mx, full_matrices=False); D = 400; V = Vt[:D].T; A, An = (X - mx) @ V, (Xn - mx) @ V


def fit(a, y, lam): return np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ (y - my))


fold = rng.permutation(len(X)) % 10; best = None
for lam in (30, 100, 300, 1000, 3000):
    P = np.zeros_like(Y)
    for f in range(10): P[fold == f] = A[fold == f] @ fit(A[fold != f], Y[fold != f], lam) + my
    r2 = 1 - ((Y - P) ** 2).sum() / ((Y - my) ** 2).sum()
    if best is None or r2 > best[0]: best = (r2, lam, P)
r2, lam, Poof = best; B = fit(A, Y, lam); R = An @ B + my
print(f'{m}: linear reader, {D} directions, ridge {lam}: {r2:.3f} of the blurred picture of a training character read out of fold from 5 repeats; new shapes read from 20 repeats')


def kmeans(x, k, seed=0, it=80):
    r = np.random.default_rng(seed); c = x[r.choice(len(x), k, replace=False)]
    for _ in range(it):
        lab = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1); c = np.stack([x[lab == j].mean(0) if (lab == j).any() else x[r.integers(len(x))] for j in range(k)])
    return lab


def tile(v, s=3): v = v.reshape(32, 32); return np.kron(np.clip(v / max(v.max(), .25) * 255, 0, 255).astype('u1'), np.ones((s, s), 'u1'))


lab = kmeans(An[:, :40], K); order = np.argsort(-np.bincount(lab, minlength=K)); c = rng.choice(len(X), 300, replace=False); labc = kmeans(A[c][:, :40], K); orderc = np.argsort(-np.bincount(labc, minlength=K))
S_, pad = 96, 4; W = Image.new('L', (K * (S_ + pad) + pad, 3 * (S_ + pad) + 3 * 14), 40); d = ImageDraw.Draw(W)
for j in range(K):
    i = np.flatnonzero(lab == order[j]); ic = c[labc == orderc[j]]; x0 = pad + j * (S_ + pad)
    W.paste(Image.fromarray(tile(R[i].mean(0))), (x0, pad)); d.text((x0, pad + S_), f'new n={len(i)}', fill=255)
    W.paste(Image.fromarray(tile(Poof[ic].mean(0))), (x0, pad + S_ + 14)); d.text((x0, pad + 2 * S_ + 14), f'train n={len(ic)}', fill=255)
    W.paste(Image.fromarray(tile(Y[ic].mean(0))), (x0, pad + 2 * S_ + 28)); d.text((x0, pad + 3 * S_ + 28), 'their truth', fill=255)
out = f'/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/e271/portraits_{m}.png'; W.save(out); print(out)
allm = Image.fromarray(np.concatenate([tile(R.mean(0), 6), tile(Poof.mean(0), 6), tile(Y.mean(0), 6)], 1)); allm.save(out.replace('portraits_', 'meanall_'))
row = lambda v: ' '.join(f'{x:.3f}' for x in v.reshape(32, 32).mean(1)[::4]); col = lambda v: ' '.join(f'{x:.3f}' for x in v.reshape(32, 32).mean(0)[::4])
print('   mean ink by row band (top to bottom): new shapes ' + row(R.mean(0)) + ' | training, read ' + row(Poof.mean(0)) + ' | training, true ' + row(Y.mean(0)))
print('   mean ink by column band (left to right): new shapes ' + col(R.mean(0)) + ' | training, read ' + col(Poof.mean(0)) + ' | training, true ' + col(Y.mean(0)))
