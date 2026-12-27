"""EXP261: uncertain Task 3 trials, drawn for the best expected score (exp260_task4/draw.py) instead of one character. Rehearsal: hidden training trials, official OCF.
usage: t3draw.py mouse decode [n=240] [steps=60] [cuts=.3,.5,.7,.9] [temp=1] [full=0] [fresh=20]      n: random hidden trials among those whose likeliest character has less than the last cut"""
import sys
import time
import multiprocessing as mp
import numpy as np
sys.path.insert(0, '../exp252_neuroclip_t3')
sys.path.insert(0, '../exp260_task4')
from imgs import OUT, X2, G, hidden, sparse, dense

if __name__ == '__main__':
    import torch
    from ocf_table import pix
    from score_actions import cpu_images
    import draw
    t0, dev = time.time(), 'cuda' if torch.cuda.is_available() else 'mps'
    m, name, arg = sys.argv[1], sys.argv[2], dict(a.split('=') for a in sys.argv[3:])
    cuts = [float(x) for x in arg.get('cuts', '.3,.5,.7,.9').split(',')]
    U = np.load(X2 / 'table2.npy').astype('f4')
    Q = np.concatenate([dense(*sparse(np.load(OUT / f'ctx_{name}_{m}_{j}.npy', mmap_mode='r')[G:])) for j in range(1, 5)]).astype('f4')
    H = np.concatenate([hidden(m, j) for j in range(1, 5)])
    mx, eu = Q.max(1), Q @ U.T
    pick = np.where(mx > .5, Q.argmax(1), eu.argmax(1))
    print(f'{m} {name}: hidden trials {len(H)}, share below', {c: round(float((mx < c).mean()), 3) for c in cuts}, flush=True)
    k = np.random.default_rng(0).permutation(np.flatnonzero(mx < cuts[-1]))[:int(arg.get('n', 240))]
    torch.manual_seed(0)
    bi = torch.as_tensor((pix > .5).astype('u1'), device=dev)
    pr = torch.as_tensor(Q[k], device=dev)**(1 / float(arg.get('temp', 1)))
    x = draw.improve(pr / pr.sum(1, keepdim=True), bi, bi[torch.as_tensor(pick[k], device=dev)].float() * .9 + .05, steps=int(arg.get('steps', 60)), full=int(arg.get('full', 0)), fresh=int(arg.get('fresh', 20)))
    x = (x * 255).round().cpu().numpy().astype('f4') / 255
    print(f'drawn | {time.time() - t0:.0f}s', flush=True)
    with mp.get_context('spawn').Pool(4) as p:
        a, b = (np.concatenate(p.map(cpu_images, list(zip(np.array_split(v, 24), np.array_split(pix[H[k]], 24))))) for v in (pix[pick[k]], x))
    lo = 0.
    for c in cuts:
        q = (mx[k] >= lo) & (mx[k] < c)
        d = (b - a)[q]
        print(f'likeliest {lo} to {c}: {q.sum()} trials ({float(((mx >= lo) & (mx < c)).mean()):.3f} of all), character {a[q].mean():.2f}, drawing {b[q].mean():.2f}, difference {d.mean():+.2f} +- {d.std() / max(1, len(d))**.5:.2f}', flush=True)
        lo = c
    print(f'whole recording: {float((b - a).mean() * (mx < cuts[-1]).mean()):+.2f} points | {time.time() - t0:.0f}s')
