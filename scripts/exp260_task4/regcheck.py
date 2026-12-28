"""EXP262: is the evidence of regev.py about the RESPONSE, or does it only prefer images in the style of the training characters? Control: the same evidence computed from the response to ANOTHER scored character.
Printed per part: advantage of the true image over the believed images (nats) with the right and with the wrong response; the same against images of each kind; and the similarity of the believed images to the truth when the evidence comes from the wrong response.
usage: regcheck.py mouse [name=curved] [a=.2] [fair=1]"""
import sys
import numpy as np
import torch
from torch.nn import functional as F
import regev
from dec import T, data
m = sys.argv[1]
arg = dict(a.split('=') for a in sys.argv[2:])
name, a, dev, t = arg.get('name', 'curved'), float(arg.get('a', .2)), 'cuda', 2.5 if m == 'mice1' else 1.5
p = np.load(T / 'pool.npz')
img, kind = p['images'], p['kind']
f = regev.features(img, dev)
maps = F.normalize(f[:, :2048], dim=1)
g = lambda x: torch.as_tensor(np.asarray(x, 'f8'), device=dev)
out = []
for k in range(8):
    d = data(m, 6, f'_E{k}', 300, .5, None, 'oofE')
    held = d['held']
    use = np.array([1, 1, 1, .5, 0, 0, 0, 0, 0, 0])[kind]
    use[held] = 0
    use[np.load(T / f'bad{k}.npy')] = 0
    w = np.flatnonzero(use > 0)
    A = torch.linalg.cholesky(torch.linalg.inv(g(d['H'] @ d['H'].T + np.diag(d['noise']**2 / 5))))
    x, y = g(d['P'][w]) @ A, g(d['Y'][held]) @ A
    enc = (y @ x.T - .5 * (x**2).sum(1) + g(np.log(use[w]))) / t
    n = len(held)
    # the scored characters are put at the end of the practice list, only to read their evidence
    ww = np.r_[w, held]
    tr = np.setdiff1d(np.arange(2748), held)
    right = regev.evidence(d['Y'], tr, d['Y'][held], f, ww, name, a=a, fair=arg.get('fair', '1') == '1').double()      # contains the weight a
    wrong = torch.roll(right, 1, 0)                                   # row i: evidence from the response to character i - 1
    S = maps[torch.as_tensor(held, device=dev)] @ maps[torch.as_tensor(w, device=dev)].T
    i = torch.arange(n, device=dev)
    q = torch.softmax(enc, 1)
    row = []
    for e in (right, wrong):
        tv, l = e[i, len(w) + i], e[:, :len(w)]
        q2 = torch.softmax(enc + l, 1)
        row += [float((tv - (q * l).sum(1)).mean()), float((q2 * S).sum(1).mean() - (q * S).sum(1).mean())]
        row += [float((tv - l[:, torch.as_tensor(kind[w] == c, device=dev)].mean(1)).mean()) for c in range(4)]
    out.append(row)
    if k == 0:
        print(f'{m} {name}: part 0', np.round(row, 3), flush=True)
r = np.array(out).mean(0)
for i, s in enumerate(('right response', 'wrong response')):
    v = r[6 * i:6 * i + 6]
    print(f'{m} {name} x {a}, fair {arg.get("fair", "1")}, {s}: true image ahead of the believed images by {v[0]:+.2f} nats (weighted); similarity of the belief to the truth {v[1]:+.4f}; ahead of the average known / font / recombined / stroke image by {v[2]:+.2f} / {v[3]:+.2f} / {v[4]:+.2f} / {v[5]:+.2f}')
