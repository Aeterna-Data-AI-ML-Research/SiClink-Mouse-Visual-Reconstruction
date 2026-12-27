"""EXP262: is the model error behind the Task 4 belief too large because the response directions are chosen with predictions of the TRAINING characters in them (the networks have learned part of their trial noise)?
For three choices of the directions: variance of the left-out rest of the 2,404 characters that measure the error, against the rest of the 343 check characters no network has seen. Then what matters: likelihood of the
measured check responses and place of the true picture among the candidates (light and ordinary pictures of the practice set), 5 trials.
Training recordings only.      usage: bias.py mouse"""
import sys, time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T
t0, m = time.time(), sys.argv[1]
M, N = 300, 2748
f, e, o = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz'), np.load(T / f'oofu_{m}.npz')
W, held, tr = e['W'].astype('f4'), e['held'], f['tr'].astype('f4')
P = np.concatenate([e['pred'][i:i + 8192].astype('f4') @ W for i in range(0, len(e['pred']), 8192)]); K = tr.shape[1]
print(f'{m}: predictions {e["pred"].shape}, W {W.shape}, trials {tr.shape}, check characters {len(held)}, characters for the error {len(np.setdiff1d(o["ids"], held))}')
kind = np.load(T / 'pool.npz')['kind']; every = np.arange(N); rest = np.setdiff1d(every, held)
B = [(0, 10), (10, 30), (30, 60), (60, 100), (100, 150), (150, 220), (220, 300)]
fb = lambda v: ' '.join(f'{np.mean(v[a:b]):6.3f}' for a, b in B)
i = np.setdiff1d(o['ids'], held); op = o['pred'][np.searchsorted(o['ids'], i)].astype('f4') @ W


def run(name, pick, shr=.5, est='oof', show=True):
    c = P[pick].mean(0); ev, V = np.linalg.eigh(np.cov((P[pick] - c).T)); V = np.ascontiguousarray(V[:, ::-1][:, :M]).astype('f4')
    Y1 = ((tr.reshape(-1, tr.shape[-1]) @ W - c) @ V).reshape(N, K, M); Y = Y1.mean(1); X = (P - c) @ V
    a, b = (op - c) @ V, Y[i]
    am, bm = a.mean(0), b.mean(0); cov, var = ((a - am) * (b - bm)).mean(0), ((a - am)**2).mean(0); k = 30 / len(i); g0 = cov.sum() / var.sum()
    g = np.clip((cov + k * var.mean() * g0) / (var + k * var.mean()), 0, 1.5)
    r = b - bm - g * (a - am); rn = (Y1[i] - Y1[i].mean(1, keepdims=True)).reshape(-1, M); noise = (rn**2).sum(0) / (len(i) * (K - 1))
    C = r.T @ r / len(i); C = (1 - shr) * C + shr * np.diag(np.diag(C)) - np.diag(noise / K)
    l, Q = np.linalg.eigh(C); C = (Q * l.clip(1e-4)) @ Q.T
    X = g * (X - am) + bm; q = Y[held]; rc = q - X[held]
    S = C + np.diag(noise / K); L = np.linalg.cholesky(np.linalg.inv(S)); ld = np.linalg.slogdet(S)[1]
    cand = np.r_[held, np.flatnonzero(kind[N:] <= 1) + N]                       # the unseen check characters themselves + ordinary characters outside the training list
    qa, xa = q @ L, X[cand] @ L; lp = qa @ xa.T - .5 * (xa**2).sum(1)
    true = lp[np.arange(len(held)), np.arange(len(held))]; rank = (lp > true[:, None]).sum(1)
    best = max((np.mean(true / t - np.log(np.exp((lp - lp.max(1, keepdims=True)) / t).sum(1)) - lp.max(1) / t), t) for t in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8))
    ll = -.5 * ((rc @ L)**2).sum(1).mean() - .5 * ld
    if show:
        print(f'  {name}\n      spread of the pictures   {fb(X[N:].var(0))}\n      error, 2,404 characters  {fb(np.diag(C))}\n      error, check characters  {fb((rc**2).mean(0) - noise / K)}\n      variance measured, 2,404 {fb(Y[i].var(0))} | check {fb(q.var(0))}')
    print(f'      {name[:30]:30s} likelihood of a check response {ll:8.2f} | true picture first {np.mean(rank == 0):.3f}, in the first 10 {np.mean(rank < 10):.3f}, median place {np.median(rank):.0f}, log belief {best[0]:.3f} at temperature {best[1]} | {time.time() - t0:.0f}s', flush=True)
    return best


pic = np.arange(len(P))
run('as in use: every third picture', pic[::3])
run('without the training characters', np.setdiff1d(pic[::3], rest))
run('only pictures nobody recorded', np.setdiff1d(pic[N:], [])[::3])
