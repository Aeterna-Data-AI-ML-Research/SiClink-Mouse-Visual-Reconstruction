"""EXP262: is the model error behind the Task 4 belief too large because the response directions are chosen with predictions of the TRAINING characters in them (the networks have learned part of their trial noise)?
For three choices of the directions: variance of the left-out rest of the 2,404 characters that measure the error, against the rest of the 343 check characters no network has seen. Then what matters: likelihood of the
measured check responses and place of the true picture among the candidates (light and ordinary pictures of the practice set), 5 trials.
Training recordings only.      usage: errfix.py mouse [M=300] [repeats=5]
This part: the error matrix corrected, judged on the half of the check characters that did not take part in the correction (10 random halves, both ways)."""
import sys, time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T
t0, m = time.time(), sys.argv[1]
M, N = int(sys.argv[2]) if len(sys.argv) > 2 else 300, 2748
f, e, o = np.load(T / f'f_{m}_6.npz'), np.load(T / f'e_{m}_6_famb.npz'), np.load(T / f'oofu_{m}.npz')
W, held, tr = e['W'].astype('f4'), e['held'], f['tr'].astype('f4')
P = np.concatenate([e['pred'][i:i + 8192].astype('f4') @ W for i in range(0, len(e['pred']), 8192)]); K = tr.shape[1]
print(f'{m}: predictions {e["pred"].shape}, W {W.shape}, trials {tr.shape}, check characters {len(held)}, characters for the error {len(np.setdiff1d(o["ids"], held))}')
kind = np.load(T / 'pool.npz')['kind']; every = np.arange(N); rest = np.setdiff1d(every, held)
B = [b for b in [(0, 10), (10, 30), (30, 60), (60, 100), (100, 150), (150, 220), (220, 300)] if b[1] <= M]
fb = lambda v: ' '.join(f'{np.mean(v[a:b]):6.3f}' for a, b in B)
i = np.setdiff1d(o['ids'], held); op = o['pred'][np.searchsorted(o['ids'], i)].astype('f4') @ W



c = P[::3].mean(0); ev, V = np.linalg.eigh(np.cov((P[::3] - c).T)); V = np.ascontiguousarray(V[:, ::-1][:, :M]).astype('f4')
Y1 = ((tr.reshape(-1, tr.shape[-1]) @ W - c) @ V).reshape(N, K, M); Y = Y1.mean(1); X0 = (P - c) @ V
a, b = (op - c) @ V, Y[i]; am, bm = a.mean(0), b.mean(0); cov, var = ((a - am) * (b - bm)).mean(0), ((a - am)**2).mean(0); k = 30 / len(i); g0 = cov.sum() / var.sum()
g = np.clip((cov + k * var.mean() * g0) / (var + k * var.mean()), 0, 1.5); r = b - bm - g * (a - am)
rn = lambda j: ((Y1[j] - Y1[j].mean(1, keepdims=True)).reshape(-1, M)**2).sum(0) / (len(j) * (K - 1))
no, nc = rn(i), rn(held)
print('      trial noise, 2,404 characters', fb(no), '\n      trial noise, check          ', fb(nc))
REP = int(sys.argv[3]) if len(sys.argv) > 3 else 5            # 20: the measured rest of a check character, shrunk per direction to the size it has with 20 trials
cand = np.r_[held, np.arange(N, len(P))]
X = (g * (X0 - am) + bm); rc = Y[held] - X[held]
psd = lambda C: (lambda l, Q: (Q * l.clip(1e-4)) @ Q.T)(*np.linalg.eigh(C))
sh = lambda C, s: (1 - s) * C + s * np.diag(np.diag(C))
C0 = r.T @ r / len(i)
smooth = lambda v: np.array([np.mean(v[max(0, j - max(2, j // 4)):j + max(2, j // 4) + 1]) for j in range(M)])
TT = (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8)


def judge(C, h, n5, sc):
    S = psd(C) + np.diag(n5 / REP); rs = rc[h] * sc; L = np.linalg.cholesky(np.linalg.inv(S)); ld = np.linalg.slogdet(S)[1]
    xa = X[cand] @ L; lp = ((X[held][h] + rs) @ L) @ xa.T - .5 * (xa**2).sum(1); t = lp[np.arange(len(h)), h]
    m0 = lp.max(1, keepdims=True)
    return -.5 * ((rs @ L)**2).sum(1).mean() - .5 * ld, np.mean((lp > t[:, None]).sum(1) == 0), [np.mean((t - m0[:, 0]) / u - np.log(np.exp((lp - m0) / u).sum(1))) for u in TT]


R_ = {}
for rep in range(5):
    q = np.random.default_rng(rep).permutation(len(held)); half = (q[:len(q) // 2], q[len(q) // 2:])
    for fit, h in (half, half[::-1]):
        e0 = np.diag(C0) - no / K; e1 = (rc[fit]**2).mean(0) - no / K
        ratio = np.clip(smooth(np.maximum(e1, 0)) / np.maximum(smooth(e0), 1e-4), .05, 1.5); D = np.sqrt(ratio)
        Cf = sh(C0, .5) - np.diag(no / K)
        A = {'as in use': Cf, 'error scaled per direction': D[:, None] * psd(Cf) * D, 'the same, shrunk .8': D[:, None] * psd(sh(C0, .8) - np.diag(no / K)) * D,
             'the same, diagonal only': D[:, None] * psd(sh(C0, 1.) - np.diag(no / K)) * D, 'whole error x common factor': psd(Cf) * (e1.sum() / e0.sum()),
             'from the check half itself, .5': sh(rc[fit].T @ rc[fit] / len(fit), .5) - np.diag(no / K)}
        et = np.maximum(smooth(np.maximum(e1, 0)), 1e-3); sc = np.sqrt((et + no / REP) / (et + no / K))
        for n, C in A.items():
            R_.setdefault(n, []).append(judge(C, h, no, sc))
e1 = (rc**2).mean(0) - no / K; M == 300 and np.savez(f'/tmp/siclink262/errfix_{m}.npz', ratio=np.clip(smooth(np.maximum(e1, 0)) / np.maximum(smooth(np.diag(C0) - no / K), 1e-4), .05, 1.5), V=V, W=W[:1])
q = np.random.default_rng(99).permutation(len(held)); A_ = q[:len(q) // 2]; e2 = np.maximum((rc[A_]**2).mean(0) - no / K, 0)       # half A corrects, half B judges (errgpu.py)
Cf = sh(C0, .8) - np.diag(no / K); D = np.sqrt(np.clip(smooth(e2) / np.maximum(smooth(np.diag(C0) - no / K), 1e-4), .05, 1.5)); et = np.maximum(smooth(e2), 1e-3)
M == 300 and np.savez(f'/tmp/siclink262/up_b/errhalf_{m}.npz', Ea=(H0 := psd(sh(C0, .5) - np.diag(no / K))).astype('f4'), Et=(D[:, None] * psd(Cf) * D).astype('f4'), noise2=no.astype('f4'), judge=q[len(q) // 2:], scale=np.sqrt((et + no / 20) / (et + no / K)).astype('f4'))
print('      ratio check / 2,404', fb(np.clip(np.maximum((rc**2).mean(0) - no / K, 0) / np.maximum(np.diag(C0) - no / K, 1e-4), 0, 3)))
for n, v in R_.items():
    l = np.mean([x[2] for x in v], 0); b_ = l.argmax()
    print(f'      {n:32s} likelihood {np.mean([x[0] for x in v]):8.2f} | true picture first {np.mean([x[1] for x in v]):.3f} | log belief {l[b_]:.3f} at temperature {TT[b_]}; at 1: {l[0]:.3f}, 2: {l[2]:.3f}, 3: {l[4]:.3f}', flush=True)
print(f'{time.time() - t0:.0f}s')
