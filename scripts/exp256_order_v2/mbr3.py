"""EXP264: Task 3, trials the decode is unsure about: the pixel adjustment of Task 4 (exp260_task4/mbr.py: gradient ascent on the mean differentiable OCF against images drawn from the belief) with the belief over the 2,748 characters.
So far such trials get the character with the best expected score, or the image of a network trained for this (imgs2.py), which gains next to nothing.
Judged by the EXPECTED official OCF under the belief (20 likeliest characters, official CPU scorer), which has far less noise than the score of the one true character; that one is shown too.
usage: mbr3.py NAME mouse lo hi n [full=1] [steps=80] [lr=.4] [fresh=10] [k=20]        n rehearsal trials with certainty lo..hi"""
import sys, time
import multiprocessing as mp
import numpy as np
sys.path[:0] = ['../exp252_neuroclip_t3', '../exp260_task4']


def official(a):
    from score_actions import cpu_images
    return cpu_images(a)


if __name__ == '__main__':
    import torch
    from pathlib import Path
    from torch.nn import functional as F
    from ocfdiff import PAD, SH, fields, filt, unit
    from ocf_table import pix
    from nce import OUT
    from passchain import G
    from clues7 import sets
    t0 = time.time(); name, m, lo, hi, n_ = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]); arg = dict(fresh='10', steps='80', lr='.4', k='20'); arg.update(a.split('=') for a in sys.argv[6:])
    dev = 'cuda' if torch.cuda.is_available() else 'mps'; steps, lr, n = int(arg['steps']), float(arg['lr']), 24; torch.manual_seed(0)
    src = Path('../exp260_task4/mbr.py').read_text(); exec(src[src.index('L_ = 64 + 2 * PAD'):src.index('def several')])                                  # Best, targets, score, improve: the code of Task 4 itself
    U = np.load('../../runs/exp252_neuroclip_t3/table2.npy').astype('f4') if Path('../../runs/exp252_neuroclip_t3/table2.npy').exists() else np.load(__import__('imgs').X2 / 'table2.npy').astype('f4')
    Q, H = [], []
    for j in range(1, 5): c = np.load(OUT / f'ctx_{name}_{m}_{j}.npy', mmap_mode='r')[G:].astype('f4'); Q.append(c / c.sum(1, keepdims=True)); H.append(sets(m, 'p2')[j])
    Q, H = np.concatenate(Q), np.concatenate(H); mx = Q.max(1); i = np.flatnonzero((mx >= lo) & (mx < hi)); i = np.random.default_rng(0).permutation(i)[:n_]; q, h = Q[i], H[i]
    A = np.where(q.max(1) > .5, q.argmax(1), (q @ U.T).argmax(1)); bi = torch.as_tensor((pix >= .5).astype('u1'), device=dev)
    x, a, b = improve(torch.log(torch.as_tensor(q, device=dev) + 1e-9), torch.as_tensor(pix[A], device=dev).float() * .9 + .05, 1.); x = (x * 255).round().byte().cpu().numpy().astype('f4') / 255
    print(f'{m} {name}, certainty {lo} to {hi} ({((mx >= lo) & (mx < hi)).mean():.3f} of the trials), {len(i)} trials: expected by the drawing step itself {a:.1f} -> {b:.1f} | {time.time() - t0:.0f}s', flush=True)
    K = int(arg['k']); o = np.argsort(-q, 1)[:, :K]; w = np.take_along_axis(q, o, 1); cov = w.sum(1); w = w / cov[:, None]
    job = [(np.repeat(x[r:r + 1], K, 0), pix[o[r]]) for r in range(len(i))] + [(np.repeat(pix[A[r]][None], K, 0), pix[o[r]]) for r in range(len(i))] + [(x, pix[h]), (pix[A], pix[h])]
    with mp.get_context('spawn').Pool(4) as p: s = p.map(official, job, chunksize=2)
    n = len(i); e1, e0 = (np.array([(np.asarray(s[z + r]) * w[r]).sum() for r in range(n)]) for z in (0, n)); d = e1 - e0; best = np.maximum(d, 0)
    print(f'expected official OCF ({cov.mean():.2f} of the belief covered): character {e0.mean():.2f}, adjusted {e1.mean():.2f}, difference {d.mean():+.2f} +- {d.std() / n**.5:.2f}, better in {(d > 0).mean():.2f}, using the better one {best.mean():+.2f}; true character: {np.mean(s[-1]):.1f} -> {np.mean(s[-2]):.1f} | {time.time() - t0:.0f}s')
    np.savez(f'/tmp/siclink262/mbr3_{m}_{lo}_{arg.get("full", 0)}.npz', x=x, A=A, i=i, e0=e0, e1=e1, mx=mx[i])
