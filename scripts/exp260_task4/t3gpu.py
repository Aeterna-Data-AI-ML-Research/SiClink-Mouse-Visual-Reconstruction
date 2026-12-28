"""EXP262: uncertain Task 3 trials (rehearsal, hidden TRAINING trials, t3pack.py) drawn for the best expected score with and without the alignment of the official scorer, against the chosen character; official OCF.
usage: t3gpu.py mouse [steps=120]"""
import sys
import time
import numpy as np
import torch
import draw
import ocfdiff
t0, dev, m = time.time(), 'cuda', sys.argv[1]
arg = dict(a.split('=') for a in sys.argv[2:])
z = np.load(f'/tmp/siclink260/t3_{m}.npz')
bi, pr = torch.as_tensor(z['pix'], device=dev), torch.as_tensor(z['Q'], device=dev)
mx, all_mx, y = z['mx'], z['all_mx'], z['pix'][z['true']].astype('f4')
s0 = bi[torch.as_tensor(z['pick'], device=dev)].float()
res = {'chosen character': s0.cpu().numpy()}
for full, fresh, anchor in ((1, 10, .3), (1, 10, .6)) if 'anchor' in arg else ((0, 20, 0), (1, 10, 0)):
    torch.manual_seed(0)
    x = draw.improve(pr / pr.sum(1, keepdim=True), bi, s0 * .9 + .05, steps=int(arg.get('steps', 120)), full=full, fresh=fresh, anchor=anchor)
    res[f'drawing, full={full}' + (f' anchor {anchor}' if anchor else '')] = (x * 255).round().cpu().numpy().astype('f4') / 255
    print(f'{m} full={full} drawn {time.time() - t0:.0f}s', flush=True)
v = {k: np.asarray(ocfdiff.fast(x, y)) for k, x in res.items()}
np.savez_compressed(f'/workspace/siclink/out/t3gpu_{m}{"_anchor" if "anchor" in arg else ""}.npz', mx=mx, **{k.replace(' ', '_').replace(',', ''): a for k, a in v.items()})
base, tot = v['chosen character'], {k: 0. for k in v}
for lo, hi in ((0, .15), (.15, .3), (.3, .5), (.5, .7), (.7, .9), (.9, .95)):
    q, w = (mx >= lo) & (mx < hi), float(((all_mx >= lo) & (all_mx < hi)).mean())
    if q.sum() > 3:
        print(f'{m} likeliest {lo} to {hi}: {q.sum()} trials ({w:.3f} of all): ' + ' | '.join(f'{k} {a[q].mean():.2f} ({(a - base)[q].mean():+.2f} +- {(a - base)[q].std() / q.sum()**.5:.2f})' for k, a in v.items()))
        for k, a in v.items():
            tot[k] += w * float((a - base)[q].mean())
print(m, 'whole recording, all trials below 95% drawn:', {k: round(a, 3) for k, a in tot.items()}, f'{time.time() - t0:.0f}s')
