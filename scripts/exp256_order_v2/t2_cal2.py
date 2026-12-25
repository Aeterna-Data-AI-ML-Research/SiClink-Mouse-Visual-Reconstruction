"""EXP256: joint scale of the two Task 2 starts in their own raw units, fitted on the solved mouse 1 session, applied unchanged to mouse 2"""
import numpy as np, torch
from nce import Rec, OUT, dev; from groups import win, sink; from tmpl import scores; from passchain import G
ar = torch.arange(G, device=dev); best = None
for m in ('mice1', 'mice2'):
    r = Rec(m, 5); q = torch.as_tensor(np.asarray(r.label), device=dev); z = np.load(OUT / f't2_start_{m}.npz'); A = torch.as_tensor(z['logits'], device=dev); B = scores(win(r), q, m, [1, 2, 3, 4], 1., .1, dims=100)
    print(m, 'spread', float((A - A.mean(1, True)).std()), float((B - B.mean(1, True)).std()))
    t = torch.as_tensor(np.load(OUT / f'groups_{m}_5.npz')['R'].astype('f4').argmax(1), device=dev)
    if m == 'mice1':
        for wa in (0, .005, .01, .015, .02, .03, .04, .06):
            for wb in (0, .05, .1, .15, .2, .3, .4):
                if wa + wb == 0: continue
                R = sink(wa * A + wb * B); bits = float(torch.log2(R[ar, t].clamp_min(1e-9)).mean()) + np.log2(G)
                if best is None or bits > best[0]: best = (bits, wa, wb, float(R.amax(1).mean()), float((R.argmax(1) == t).float().mean()))
        print('mouse 1 best: bits, wa, wb, claims, right', best)
    else:
        v = np.load(OUT.parent / 'exp252_neuroclip_t3/v10_t1t2.npz')['task2_mice2_session5']; pix = (np.load('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/pictures.npz')['images'] >= 128).astype('u1'); key = {p.tobytes(): i for i, p in enumerate(pix)}; v = torch.as_tensor([key[(x >= 128).astype('u1').tobytes()] for x in v], device=dev)
        R = sink(best[1] * A + best[2] * B); print('mouse 2 claims', float(R.amax(1).mean()), 'same as v10', float((R.argmax(1) == v).float().mean()))
    np.save(OUT / f't2_em_{m}.npy', torch.log(sink(best[1] * A + best[2] * B) + 1e-7).cpu().numpy())
