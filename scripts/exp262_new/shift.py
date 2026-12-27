"""EXP262: are the test trials of a recording in another state than its training trials? Training characters are spread over five passes, so slow drift averages out in their means;
a block of test trials shown at one end of the session keeps its state in all 20 repeats, and the evidence of mbr.py treats that as if it were noise of single trials.
Part 1, without any model: mean of all test trials against the mean of all training trials, in units of the noise of one trial. Recordings 1 to 4: test = Task 1 (ordinary characters, so the content is the same on average
and the difference is the state alone). Recording 6: test = the new shapes (content AND state).
Part 2, recording 1, with the truth of Task 1 (allowed: Tasks 1 to 3): response minus prediction for the TRUE image, its mean over the block, and where the true image ranks in the practice set
as it is / with the block mean taken out without labels (mean of the test block minus mean of the training characters) / with the true mean error taken out.
Part 3, recording 6: the same block mean for the new shapes, and how much of it the believed images explain. A DIAGNOSIS on this computer, nothing is fed back.      usage: shift.py mouse"""
import sys
import time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m = time.time(), sys.argv[1]

print(f'{m}, part 1, no model: shift of the test block, per feature in units of the noise of ONE trial (a mean of 20 independent trials has .22; by chance alone the shift would be .015)', flush=True)
for j in (1, 2, 3, 4, 6):
    f = np.load(T / f'f_{m}_{j}.npz')
    tr, te = f['tr'].astype('f4'), f['te'].astype('f4')
    K, D = tr.shape[1], tr.shape[2]
    res = (tr - tr.mean(1, keepdims=True)).reshape(-1, D)
    nv = (res**2).sum(0) / (len(tr) * (K - 1))
    sv = (tr.mean(1).var(0) - nv / K).clip(1e-6)                                       # image-driven variance between characters
    d = te.mean((0, 1)) - tr.mean((0, 1))
    da, db = te[:, :10].mean((0, 1)) - tr.mean((0, 1)), te[:, 10:].mean((0, 1)) - tr.mean((0, 1))
    N = res.T @ res / (len(tr) * (K - 1))
    N = .9 * N + .1 * np.diag(np.diag(N))
    mah = d @ np.linalg.solve(N, d) / D
    sm = te.mean(1)                                                                    # per sample
    within = ((te - sm[:, None])**2).sum((0, 1)) / (len(te) * 19)                      # noise of one trial inside the test block
    print(f'   recording {j}: root mean square shift {np.sqrt((d * d / nv).mean()):.3f} (10% / 90% of the features {np.quantile(np.abs(d) / np.sqrt(nv), .1):.2f} / {np.quantile(np.abs(d) / np.sqrt(nv), .9):.2f}), '
          f'two halves of the repeats agree with r = {np.corrcoef(da, db)[0, 1]:.3f} | shift squared per whitened direction {mah:.3f} (noise of a 20-trial mean: .050) | '
          f'against the spread between characters: {np.sqrt((d * d).sum() / sv.sum()):.2f} | noise of one trial in the test block / in training {np.sqrt(within.sum() / nv.sum()):.3f} | {time.time() - t0:.0f}s', flush=True)


def ranks(Q, P, A, true=None):
    PA = P @ A
    h = .5 * (PA * P).sum(1)
    out = []
    for i in range(0, len(Q), 64):
        e = Q[i:i + 64] @ PA.T - h
        if true is not None:
            out.append((e > e[np.arange(len(e)), true[i:i + 64]][:, None]).sum(1))
        else:
            out.append(e)
    return np.concatenate(out)


def show(name, r):
    print(f'      {name:62s} true image first {np.mean(r == 0):6.1%}, among the first 10 {np.mean(r < 10):6.1%}, 100 {np.mean(r < 100):6.1%}, median place {np.median(r) + 1:.0f}', flush=True)


pool = np.load(T / 'pool.npz')['images']
sys.path.insert(0, str(R / 'sources/participant_package_en'))
from src.ocf.score import score


def believed(q, P, A, temp):
    e = ranks(q, P, A) / temp
    w = np.exp(e - e.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    pm = np.zeros((len(q), 4096), 'f4')
    for c in range(0, len(pool), 8192):
        pm += w[:, c:c + 8192] @ (pool[c:c + 8192].reshape(-1, 4096) >= 128).astype('f4')
    return pm, w


mean_img = (pool[:2748] >= 128).reshape(2748, -1).mean(0)
for j, enc, oof in ((1, '_r', False),):
    d = data(m, j, enc, 300, .5, None, oof)
    t1 = np.load(R / 'runs/exp257_t1_clean/t1_order.npz')
    truth = (t1['images'][t1['top'][(0 if m == 'mice1' else 4) + j - 1]] >= 128).reshape(340, -1).astype('f4')
    Q, P, Y, noise, H = d['Q'], d['P'], d['Y'], d['noise'], d['H']
    v20 = noise**2 / 20
    naive = Q.mean(0) - Y.mean(0)
    hd = Y[d['held']] - P[d['held']]
    print(f'{m}, part 2, recording {j} (Task 1 block, the 340 true pictures are NOT in the practice set): block mean (test mean minus training mean) squared per direction {(naive**2).mean():.3f}, largest five {np.sort(naive**2)[::-1][:5].round(2)}; '
          f'spread between Task 1 characters {Q.var(0).mean():.3f}, between training characters {Y.var(0).mean():.3f}; noise of a 20-trial mean {v20.mean():.3f}; error of the model on check characters {(hd**2).mean():.3f}', flush=True)
    A = np.linalg.inv(H @ H.T + np.diag(v20))
    for temp in (2., 3.5, 6.):
        for name, q in (('as it is', Q), ('block mean taken out', Q - naive), ('half of it taken out', Q - .5 * naive)):
            pm, w = believed(q, P, A, temp)
            c = np.mean([np.corrcoef(a - mean_img, b - mean_img)[0, 1] for a, b in zip(pm, truth)])
            sc = np.asarray(score((np.round(pm[::2] * 255) / 255).reshape(-1, 64, 64), truth[::2].reshape(-1, 64, 64), device='cpu', batch_size=16))
            print(f'      temperature {temp:3.1f}, {name:22s}: average believed image against the truth: correlation {c:.3f}, official OCF of the average image (170 characters) {sc.mean():.2f} +- {sc.std() / len(sc)**.5:.2f}; '
                  f'ink of the believed images {pm.mean():.3f} (truth {truth.mean():.3f}) | {time.time() - t0:.0f}s', flush=True)

d = data(m, 6, '_famb', 300, .5, None, 'oofu')
Q, P, Y, noise, H = d['Q'], d['P'], d['Y'], d['noise'], d['H']
v20 = noise**2 / 20
naive = Q.mean(0) - Y.mean(0)
A = np.linalg.inv(H @ H.T + np.diag(v20))
print(f'{m}, part 3, recording 6: mean of the new shapes minus mean of the training characters, squared per direction {(naive**2).mean():.3f} (spread between new shapes {Q.var(0).mean():.3f}, between training characters {Y.var(0).mean():.3f}, '
      f'noise of a 20-trial mean {v20.mean():.3f})', flush=True)
for name, q in (('as it is', Q), ('block mean taken out', Q - naive)):
    e = ranks(q, P, A) / 3.5
    w = np.exp(e - e.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    pm = w @ P
    rr = q - pm
    ink = (w @ (pool.reshape(len(pool), -1) >= 128).mean(1))
    print(f'   {name:22s}: believed images explain the shapes with a rest of {(rr**2).mean():.3f} per direction, common part of the rest {(rr.mean(0)**2).mean():.4f}; mean ink of the believed images {ink.mean():.3f} '
          f'(training characters {(pool[:2748] >= 128).mean():.3f}); effective number of images per shape {np.median(1 / (w**2).sum(1)):.0f} | {time.time() - t0:.0f}s', flush=True)
