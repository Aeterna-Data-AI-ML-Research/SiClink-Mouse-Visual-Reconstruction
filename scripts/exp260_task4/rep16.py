"""EXP260: how do the score and the best certainty of the drawings change with the number of repeats? Session 6 has 5 repeats of the known characters, the real shapes have 20. Recordings 1-4 together have 16 training repeats
of every character by the same neurons. This script makes a 'recording 7' of them for mbr.py (rec=7): responses f_{mouse}_7 (repeats ordered so that the first 4 come from the four recordings, and so on), predictions of the
vision models u1-u4 (they never saw the check characters) for all practice images e_{mouse}_7_Z, honest predictions of the other characters (r1-r7) oofz_{mouse}. Training trials only.       usage: rep16.py"""
import sys, time
import numpy as np
import torch
from resp import T, dev, E, B
t0, N = time.time(), 2748
img = np.load(T / ('poolo.npz' if (T / 'poolo.npz').exists() else 'pool.npz'))['images']
rng = lambda: np.random.default_rng(9).permutation(N)
G = {'mice1': 134, 'mice2': 78}


def readouts(tag, x):
    """mean prediction for recordings 1-4 [n, units x steps] per mouse"""
    fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(dev)
    wt = torch.load(T / f'core_{tag}.pt')
    q = E.V6CrossMouseModel({'mice1': (134, 12, 4), 'mice2': (78, 12, 4), 'm16': (125, 12, 1), 'm26': (68, 12, 1)}, in_ch=fe.out_ch, use_sp_resid=True, fine_ch=wt['readouts.m16.fine_w'].shape[1],
                            core_ch=wt['readouts.m16.feat_w'].shape[1], temp_rank=wt['readouts.m16.feat_w'].shape[2]).to(dev)
    q.load_state_dict({k: v.to(dev) for k, v in wt.items()})
    q.eval()
    o = {m: [] for m in G}
    with torch.no_grad():
        for i in range(0, len(x), 512):
            a, b = q.core(fe((torch.as_tensor(x[i:i + 512], device=dev).float() / 255)[:, None]))
            for m in G:
                o[m].append((sum(q.readouts[m].forward_single(a, b, sess_idx=s) for s in range(4)).flatten(1) / 4).cpu().numpy())
    return {m: np.concatenate(v) for m, v in o.items()}


te = np.sort(rng()[:N // 8])
P = {m: 0. for m in G}
for t in ('u1', 'u2', 'u3', 'u4'):
    r = readouts(t, img)
    P = {m: P[m] + r[m] / 4 for m in G}
print(f'practice images predicted | {time.time() - t0:.0f}s', flush=True)
ids, own = [], {m: [] for m in G}
for k in range(1, 8):
    i = np.array_split(rng(), 8)[k]
    r = readouts(f'r{k}', img[i])
    ids.append(i)
    for m in G:
        own[m].append(r[m])
ids = np.concatenate(ids)
o = ids.argsort()
for m in G:
    if (T / f'f_{m}_7.npz').exists():
        tr = np.load(T / f'f_{m}_7.npz')['tr'].astype('f4')
    else:
        tr = np.stack([np.load(T / f'f_{m}_{j}.npz')['tr'] for j in (1, 2, 3, 4)], 2)        # [character, repeat, recording, features]
        tr = tr.reshape(N, 16, -1)
    W = E.compute_whitener((tr - tr.mean(1, keepdims=True)).reshape(-1, tr.shape[2])[::2] * np.sqrt(16 / 15), alpha=.45)
    if not (T / f'f_{m}_7.npz').exists():
        np.savez(T / f'f_{m}_7.npz', tr=tr)
    np.savez(T / f'e_{m}_7_Z.npz', pred=P[m].astype('f4'), held=te, W=W)
    np.savez(T / f'oofz_{m}.npz', ids=ids[o], pred=np.concatenate(own[m])[o])
    A, p, c = tr[te].mean(1) @ W, P[m][te] @ W, tr.mean((0, 1)) @ W
    n = (((tr[te] - tr[te].mean(1, keepdims=True)) @ W)**2).sum() / 15 / 16
    print(f'{m}: share of the repeatable response explained {1 - (((A - p)**2).sum() - n) / (((A - c)**2).sum() - n):.3f} | {time.time() - t0:.0f}s', flush=True)
