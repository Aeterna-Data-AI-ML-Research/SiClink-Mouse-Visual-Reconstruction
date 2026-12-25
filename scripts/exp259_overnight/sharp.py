"""EXP259: strength of the scores in the one-to-one matching, and sharper probabilities after it. Weights as in assign2.py, every recording decoded with weights from the other three.     usage: sharp.py mouse tags"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
import assign2 as a2
from assign2 import *
D = load('reh', tags)
W = [fit(D, [i for i in range(4) if i != j]) for j in range(4)]
for g in (.7, .85, 1., 1.2, 1.5, 2., 3.):
    r, b, bs, cal = [], [], {k: [] for k in (1., 1.3, 1.6, 2.)}, []
    for d, w in zip(D, W):
        R = match(d, w * g)
        C = torch.zeros(len(R), G).index_add_(1, d['open'] % G, R)[G:]
        i, h = torch.arange(len(C)), torch.as_tensor(d['hid'])
        r.append((C.argmax(1) == h).float())
        cal.append(C.amax(1))
        for k in bs:
            q = (C + 1e-7)**k
            bs[k].append((torch.log2((q / q.sum(1, keepdim=True))[i, h] + 1e-6) + np.log2(G)))
    print(f'{m} strength {g}: right {torch.cat(r).mean():.4f}, mean certainty {torch.cat(cal).mean():.3f}, bits after raising the probabilities to the power', ' '.join(f'{k}: {torch.cat(v).mean():.3f}' for k, v in bs.items()), flush=True)
