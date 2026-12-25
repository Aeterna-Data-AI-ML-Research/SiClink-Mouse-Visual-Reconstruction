"""EXP256: does the recovered order hold in the Task 2 session? Groups with a confident start (from the images alone) whose characters are neighbours in the order
should contain a pair of trials that the neighbour network recognises; compared with shuffled partners. usage: s5link.py mouse_session ..."""
import sys
import numpy as np
import torch
from nce import Rec, OUT, dev
from nce5 import load5, vectors
from vec5 import compress
from groups import lse, std, G, P
from gcal import balance, J, qn, nx

for q in sys.argv[1:]:
    m, j = q.split('_')[0], int(q.split('_')[1])
    r = Rec(m, j)
    kind, lab = np.asarray(r.kind), np.asarray(r.label)
    i = np.where(kind == (0 if j < 5 else 3))[0]
    i = i[np.argsort(lab[i], kind='stable')]
    tr = torch.as_tensor(i, device=dev)
    ae, be = vectors(load5('A', m, r.U), r)
    al, bl = vectors(load5('L', m, r.U), r)
    if j < 5:
        grp = torch.arange(G, device=dev)  # group of every character
        ok = torch.ones(G, dtype=torch.bool, device=dev)
    else:
        em = torch.as_tensor(np.load(OUT / f't2_em_{m}.npy'), device=dev).exp()
        c, g = em.max(0)
        grp, ok = g, c > .6
        X2 = OUT.parent / 'exp252_neuroclip_t3'
        pix = (np.load('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/pictures.npz')['images'] >= 128).astype('u1')
        key = {q_.tobytes(): i_ for i_, q_ in enumerate(pix)}
        v_ = torch.as_tensor([key[(x >= 128).astype('u1').tobytes()] for x in np.load(X2 / 'v10_t1t2.npz')[f'task2_{m}_session5']], device=dev)
        pk = em.argmax(1)
        same = torch.where(pk == v_)[0]
        ok = torch.zeros(G, dtype=torch.bool, device=dev)
        ok[pk[same]] = True
        grp = grp.clone()
        grp[pk[same]] = same
        print(q, 'groups where both decoders agree', len(same))
    for name, (a, b) in dict(early=(ae, be), late=(al, bl)).items():
        a, b = a[tr], b[tr]
        u, v = balance(a, b)
        E = lambda x, y: (torch.einsum('nkd,nld->nkl', a.reshape(G, 4, -1)[x], b.reshape(G, 4, -1)[y]) + u.reshape(G, 4)[x][:, :, None] + v.reshape(G, 4)[y][:, None])
        res = []
        gen = torch.Generator().manual_seed(0)
        info = torch.softmax(a[:2000] @ b.T + v, 1)
        kl = float((info * torch.log(info.clamp_min(1e-12) * len(b))).sum(1).mean())
        S, R = [], []
        for p in range(P):
            k = torch.where(ok & ok[nx[p]] & (qn[p] > .9))[0]
            if len(k) < 2:
                continue
            sc = lambda y: torch.logsumexp(E(grp[k], y).reshape(len(k), 16), 1) - np.log(16)
            S.append(sc(grp[nx[p][k]]))
            R += [sc(grp[nx[p][k]][torch.randperm(len(k), generator=gen).to(dev)]) for _ in range(20)]
        S, R = torch.cat(S), torch.cat(R)
        auc = float((S[:, None] > R[None, ::7]).float().mean())
        print(f'{q} {name}: {len(S)} linked group pairs, evidence mean {float(S.mean()):.2f} vs shuffled {float(R.mean()):.2f} | average ratio {float(S.exp().clamp(max=1e4).mean()):.1f} vs {float(R.exp().clamp(max=1e4).mean()):.2f} | AUC {auc:.3f} | network claims {kl:.2f} nats', flush=True)
