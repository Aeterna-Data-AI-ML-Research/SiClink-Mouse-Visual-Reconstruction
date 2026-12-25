"""EXP256: combine the three Task 2 starts (our NeuroCLIP, EXP192, smoothed templates).
Scales are fitted on half of the solved mouse 1 session, checked on the other half and applied unchanged to mouse 2."""
import numpy as np
import torch
from nce import Rec, OUT, dev
from groups import win, sink
from tmpl import scores
from passchain import G

ar = torch.arange(G, device=dev)
half = torch.as_tensor(np.random.default_rng(0).permutation(G) < G // 2, device=dev)


def parts(m):
    r = Rec(m, 5)
    q = torch.as_tensor(np.asarray(r.label), device=dev)
    nc = torch.as_tensor(np.load(OUT / f't2_nc_{m}.npy'), device=dev).float()
    e192 = torch.as_tensor(np.load(OUT / f't2_start_{m}.npz')['logits'], device=dev) / 25
    return [nc, e192, scores(win(r), q, m, [1, 2, 3, 4], 1., .1, dims=100) / 5]


def mix(w, E):
    return sink(sum(a * b for a, b in zip(w, E)))


def bits(w, h, E, t):
    R = mix(w, E)
    b = float(torch.log2(R[ar, t].clamp_min(1e-9))[h].mean()) + np.log2(G)
    return b, float(R.amax(1)[h].mean()), float((R.argmax(1) == t)[h].float().mean())


if __name__ == '__main__':
    E1 = parts('mice1')
    t = torch.as_tensor(np.load(OUT / 'groups_mice1_5.npz')['R'].astype('f4').argmax(1), device=dev)
    w = [1., 1., 1.]
    for step in (2., 1.5, 1.2, 1.1):
        for _ in range(3):
            for k in range(3):
                c = [w[:k] + [w[k] * f] + w[k + 1:] for f in (1 / step, 1, step)]
                w = max(c, key=lambda x: bits(x, half, E1, t)[0])
    print('weights', np.round(w, 3), '| fitted half: bits, claims, right', np.round(bits(w, half, E1, t), 3), '| other half', np.round(bits(w, ~half, E1, t), 3))
    for k, n in enumerate(('NeuroCLIP', 'EXP192', 'templates')):
        best = None
        for s in (.3, .5, .7, 1, 1.5, 2, 3):
            x = [0., 0., 0.]
            x[k] = s
            b = bits(x, half, E1, t)
            if best is None or b[0] > best[0][0]:
                best = (b, s)
        print('  alone', n, np.round(best[0], 3), 'scale', best[1])
    E2 = parts('mice2')
    v = np.load(OUT.parent / 'exp252_neuroclip_t3/v10_t1t2.npz')['task2_mice2_session5']
    pix = (np.load('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/pictures.npz')['images'] >= 128).astype('u1')
    key = {p.tobytes(): i for i, p in enumerate(pix)}
    v = torch.as_tensor([key[(x >= 128).astype('u1').tobytes()] for x in v], device=dev)
    for s in (.7, 1, 1.4, 2):
        R = mix([a * s for a in w], E2)
        print('mouse 2 scale', s, 'claims', round(float(R.amax(1).mean()), 3), 'same as v10', round(float((R.argmax(1) == v).float().mean()), 3))
    for m, E in (('mice1', E1), ('mice2', E2)):
        np.save(OUT / f't2_em_{m}.npy', torch.log(mix(w, E) + 1e-7).cpu().numpy())
