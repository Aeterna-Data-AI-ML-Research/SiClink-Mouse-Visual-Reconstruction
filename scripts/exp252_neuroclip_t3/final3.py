"""EXP252: test posteriors from weights already learned by final2.py, one recording at a time (about 0.4 GB instead of 3 GB).

  python final3.py OUT WEIGHTLOG "e70+cnn5+cnn10+nameA,nameB+..." [--no_v10]      names are saved test files, in the order of final2's --ours
"""
import re, sys
import numpy as np, torch
from nc import OUT
from fuse4 import M, PUB, lsm, sink, image_evidence
from final import v10_images, kind
name, log, names = sys.argv[1], (OUT / sys.argv[2]).read_text(), sys.argv[3].split('+'); num = lambda s: torch.tensor([float(x) for x in s.split(',')])


def one(n, m, j):
    if n == 'e70': return torch.log(torch.as_tensor(np.load(PUB / f'test_{m}_{j}.npz')['posterior']).float().clamp_min(1e-12))
    if n.startswith('cnn'): return lsm(torch.as_tensor(np.load(PUB / f'lik_test_{m}_{n[3:]}_{j}.npy')).float())
    return lsm(torch.as_tensor(np.mean([np.load(OUT / f'll_{m}_{k}.npy', mmap_mode='r')[j] for k in n.split(',')], 0)).float())


for m in M:
    a, b = re.search(m + r' weights ours \[(.*?)\] \| core, images \[(.*?)\]', log).groups(); w, v = num(a), num(b); assert len(w) == len(names) and len(v) == 8
    for j in range(4):
        q = sum(k * one(n, m, j) for k, n in zip(w, names)); c = float(sink(q).amax(1).mean())
        if '--no_v10' not in sys.argv: q = v[0] * q + sum(k * e for k, e in zip(v[1:], image_evidence(v10_images(m, j), ~kind(m, j))))
        p = sink(q); np.save(OUT / f'post_{name}_{m}_{j}.npy', p.numpy().astype('f2')); s = ''
        f = OUT / f'post_g_{m}_{j}.npy'
        if f.exists() and name != 'g': r = np.load(f).astype('f4'); s = f'same first choice as post_g {float((p.argmax(1).numpy() == r.argmax(1)).mean()):.3f}'
        print(m, j, 'mean max posterior', round(float(p.amax(1).mean()), 4), 'ours alone', round(c, 4), s, flush=True)
