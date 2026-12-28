"""Does the error model carry over from few to many repeats? Recordings 1-4 joined (16 repeats). Slopes and errors fitted on averages of 4 repeats, used for averages of 16, with trial noise as a diagonal (today) or with its full covariance.
usage: ncov.py mouse temp"""
import sys, time
import numpy as np, torch
sys.path.insert(0, '/workspace/siclink/scripts/exp260_task4')
from dec import T
import regev
t0 = time.time(); m, t = sys.argv[1], float(sys.argv[2]); N, M = 2748, 300
f, e, o, p = np.load(T/f'f_{m}_7.npz'), np.load(T/f'e_{m}_7_Z.npz'), np.load(T/f'oofz_{m}.npz'), np.load(T/'pool.npz')
W, held, tr = e['W'], e['held'], f['tr'].astype('f4')
K = tr.shape[1]
P = e['pred'].astype('f4') @ W
c = P[:N].mean(0)
V = np.ascontiguousarray(np.linalg.eigh(np.cov((P[::3] - c).T))[1][:, ::-1][:, :M])
A = (tr @ W - c) @ V                                   # [chars, trials, M]
P = (P - c) @ V
ids = np.setdiff1d(o['ids'], held)
O = (o['pred'][np.searchsorted(o['ids'], ids)].astype('f4') @ W - c) @ V
z = (A[ids] - A[ids].mean(1, keepdims=True)).reshape(-1, M)
Nf = z.T @ z / (len(ids) * (K - 1))                    # covariance of one trial
off = Nf - np.diag(np.diag(Nf))
print(f'{m}: {K} repeats, {len(ids)} characters for the errors; trial noise off the diagonal / on it (root sum of squares) {np.sqrt((off**2).sum() / (np.diag(Nf)**2).sum()):.2f}, largest directions {np.linalg.eigvalsh(Nf)[::-1][:4].round(2)} against mean {np.diag(Nf).mean():.2f}')
use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[p['kind']]; use[held] = 0
w = np.flatnonzero(use > 0); lp = np.log(use[w])
fe = regev.features(p['images'], 'cuda')[:, :2048].cpu().numpy(); fe /= np.linalg.norm(fe, axis=1, keepdims=True)
S = fe[held] @ fe[w].T
R = {}
B4 = np.stack([A[:, i * 4:i * 4 + 4].mean(1) for i in range(4)], 1); B4 -= B4.mean(0)      # is a block of 4 in the file one recording?
B5 = np.stack([A[:, i::4].mean(1) for i in range(4)], 1); B5 -= B5.mean(0)
sp = lambda b: ((b - b.mean(1, keepdims=True))**2).sum(1).mean() / 3 / (np.diag(Nf).mean() / 4)
print(f'spread between averages of 4 against trial noise alone: neighbours in the file {sp(B4):.2f}, every fourth {sp(B5):.2f}')
def run(name, fit, full, shr=.5, rep=16):
    k = {4: slice(0, 16, 4), 5: slice(0, 4), 16: slice(None)}[fit]
    b = A[ids][:, k].mean(1); n = 4 if fit < 16 else K
    am, bm = O.mean(0), b.mean(0)
    cov, var = ((O - am) * (b - bm)).mean(0), ((O - am)**2).mean(0)
    q = 30 / len(ids); g = np.clip((cov + q * var.mean() * cov.sum() / var.sum()) / (var + q * var.mean()), 0, 1.5)
    r = b - bm - g * (O - am)
    C = r.T @ r / len(ids)
    if full:
        Z = .95 * Nf + .05 * np.diag(np.diag(Nf))
        C = C - Z / n
        C = (1 - shr) * C + shr * np.diag(np.diag(C))
    else:
        Z = np.diag(np.diag(Nf))
        C = (1 - shr) * C + shr * np.diag(np.diag(C)) - Z / n
    l, B = np.linalg.eigh(C); C = (B * l.clip(1e-4)) @ B.T
    L = np.linalg.cholesky(np.linalg.inv(C + Z / rep))
    X, Y, H = (g * (P[w] - am) + bm) @ L, A[held][:, :rep].mean(1) @ L, (g * (P[held] - am) + bm) @ L
    out = []
    for tt in (t * .8, t, t * 1.25):
        l = (Y @ X.T - .5 * (X**2).sum(1)) / tt + lp; lt = ((Y * H).sum(1) - .5 * (H**2).sum(1)) / tt
        mx = np.maximum(l.max(1), lt); s = np.exp(l - mx[:, None]); 
        out.append((np.log2(np.exp(lt - mx) / (s.sum(1) + np.exp(lt - mx))), (s * S).sum(1) / s.sum(1)))
    R[name] = np.array(out)
    b0 = R[next(iter(R))][1]; v = R[name]
    err = ((Y - H)**2).mean()
    print(f'{name:58s} error/dir {err:.2f} | bits {v[0][0].mean():.3f} {v[1][0].mean():.3f} {v[2][0].mean():.3f} | sim {v[0][1].mean():.4f} {v[1][1].mean():.4f} {v[2][1].mean():.4f} | against first {(v[1][0]-b0[0]).mean():+.3f} +- {(v[1][0]-b0[0]).std()/len(held)**.5:.3f}, sim {(v[1][1]-b0[1]).mean():+.4f} +- {(v[1][1]-b0[1]).std()/len(held)**.5:.4f} | {time.time()-t0:.0f}s', flush=True)
run('fitted on 16, diagonal noise (the rehearsal so far)', 16, 0)
run('fitted on 4, diagonal noise (like the real shapes)', 4, 0)
run('fitted on the first 4 in the file, diagonal noise', 5, 0)
