"""EXP262: keeps the GlyphWiki pictures (gwiki.py) that are no near-copy of a real character already in the practice set or of an earlier GlyphWiki picture (likeness of the blurred pictures below LIM). Pictures only.
usage: gwdedupe.py gw.npz LIM out_pool      out_pool: 2,748 training pictures first"""
import sys
import numpy as np
import torch
X = '/tmp/siclink260/'
gw, lim, op = sys.argv[1], float(sys.argv[2]), sys.argv[3]
g = torch.exp(-torch.arange(-4, 5).float()**2 / 2 / 1.2**2); g = (g / g.sum()).cuda()


def f(I):
    out = []
    for i in range(0, len(I), 20000):
        x = torch.from_numpy(I[i:i + 20000]).cuda().float()[:, None]
        x = torch.nn.functional.conv2d(torch.nn.functional.conv2d(x, g.view(1, 1, 1, -1), padding=(0, 4)), g.view(1, 1, -1, 1), padding=(4, 0))[:, 0, ::2, ::2].flatten(1)
        x = x - x.mean(1, keepdim=True)
        out.append((x / x.norm(dim=1, keepdim=True).clamp(min=1e-6)).half())
    return torch.cat(out)


p = np.load(X + 'poolrr.npz')['images']
z = np.load(X + 'poolxr.npz')
k = z['kind']
base = f(np.concatenate([z['images'][k <= 1], p[2748:]]))
zg = np.load(gw)
I, name = zg['images'], zg['name']
Y = f(I)
top = torch.cat([(Y[i:i + 2000] @ base.T).max(1).values for i in range(0, len(Y), 2000)]).float().cpu().numpy()
near = np.zeros(len(Y), 'f4')
for i in range(0, len(Y), 2000):
    s = Y[i:i + 2000] @ Y[:i + 2000].T
    s = s.float().tril(i - 1)
    near[i:i + 2000] = s.max(1).values.cpu().numpy()
keep = (top < lim) & (near < lim)
print(f'{len(I)} pictures; nearest real character already there: likeness mean {top.mean():.3f}, below .8 / .9 / .95: {np.mean(top < .8):.1%} / {np.mean(top < .9):.1%} / {np.mean(top < .95):.1%}; kept {keep.sum()} (no copy of the old ones: {np.sum(top < lim)}); ink {np.mean(I[keep][::20] >= 128):.3f}', flush=True)
np.savez(X + op + '.npz', images=np.concatenate([p[:2748], I[keep]]), code=np.zeros(2748 + keep.sum(), 'i8'))
np.savez('/workspace/siclink/out/gw_kept.npz', name=name[keep], top=top[keep], images=I[keep])
