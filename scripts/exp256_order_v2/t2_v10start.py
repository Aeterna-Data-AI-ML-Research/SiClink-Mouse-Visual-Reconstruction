"""EXP256: Task 2 start that also uses the published v10 answers (CC BY 4.0) as noisy evidence.
Channel: P(v10 picks v | truth g) = a for v = g, else (1 - a) * softmax over v of b * similarity(v, g). a, b and the power c of the evidence are fitted on the solved
mouse 1 session (half fit, half check). For mouse 2 only the accuracy a is re-estimated, by the likelihood of the v10 picks under our own start; the same estimate on mouse 1
shows how biased that is."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from nce import OUT, dev
from groups import sink
from passchain import G

X2 = OUT.parent / 'exp252_neuroclip_t3'
pix = (np.load('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/pictures.npz')['images'] >= 128).astype('u1')
key = {q.tobytes(): i for i, q in enumerate(pix)}
ar = torch.arange(G, device=dev)
b_ = gaussian_filter(pix.astype('f4'), (0, 2, 2)).reshape(G, -1)
b_ -= b_.mean(1, keepdims=True)
b_ /= np.linalg.norm(b_, axis=1, keepdims=True)
SIM = torch.as_tensor(b_ @ b_.T, device=dev)


def channel(v, a, b):
    q = b * SIM.clone()
    q.fill_diagonal_(-1e9)
    C = (q - torch.logsumexp(q, 0, keepdim=True))[v] + np.log(1 - a)  # [group, truth]
    C[ar, v] = np.log(a)
    return C


picks = lambda m: torch.as_tensor([key[(x >= 128).astype('u1').tobytes()] for x in np.load(X2 / 'v10_t1t2.npz')[f'task2_{m}_session5']], device=dev)
own = {m: torch.as_tensor(np.load(OUT / f't2_em_{m}.npy'), device=dev) for m in ('mice1', 'mice2')}
v = {m: picks(m) for m in own}
ml = lambda m, b: max((float(torch.logsumexp(torch.log_softmax(own[m], 1) + channel(v[m], a, b), 1).mean()), a) for a in np.arange(.04, .96, .04))[1]
t = torch.as_tensor(np.load(OUT / 'groups_mice1_5.npz')['R'].astype('f4').argmax(1), device=dev)
half = torch.as_tensor(np.random.default_rng(0).permutation(G) < G // 2, device=dev)


def bits(S, h):
    R = sink(S)
    return round(float(torch.log2(R[ar, t].clamp_min(1e-9))[h].mean()) + np.log2(G), 3), round(float(R.amax(1)[h].mean()), 3), round(float((R.argmax(1) == t)[h].float().mean()), 3)


print('mouse 1 start alone (bits, claims, right), other half', bits(own['mice1'], ~half))
best = max((bits(w * own['mice1'] + c * channel(v['mice1'], a, b), half)[0], w, c, a, b) for w in (.7, .85, 1.) for c in (.4, .6, .8, 1.) for a in (.4, .55, .7) for b in (0., 8., 16.))
_, w, c, a, b = best
print('fitted: own weight, v10 weight, a, similarity slope', best[1:], '| other half', bits(w * own['mice1'] + c * channel(v['mice1'], a, b), ~half))
e1, e2 = ml('mice1', b), ml('mice2', b)
print('accuracy of v10 estimated without labels: mouse 1', round(e1, 2), '(true', round(float((v['mice1'] == t).float().mean()), 3), ') mouse 2', round(e2, 2))
a2 = max(.05, a * e2 / e1)
S = w * own['mice2'] + c * channel(v['mice2'], a2, b)
R = sink(S)
print('mouse 2: a', round(a2, 3), 'claims', round(float(own['mice2'].exp().amax(1).mean()), 3), '->', round(float(R.amax(1).mean()), 3), '| first choice = v10', round(float((R.argmax(1) == v['mice2']).float().mean()), 3))
np.save(OUT / 't2_emv_mice2.npy', torch.log(R + 1e-7).cpu().numpy())
np.save(OUT / 't2_emv_mice1.npy', torch.log(sink(w * own['mice1'] + c * channel(v['mice1'], a, b)) + 1e-7).cpu().numpy())
