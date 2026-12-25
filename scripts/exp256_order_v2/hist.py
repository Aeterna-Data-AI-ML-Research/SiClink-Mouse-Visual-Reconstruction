"""Where do confident links rank in each session's raw evidence? A mix of right and wrong links would give two humps."""
import sys; import numpy as np, torch
from tok import RT, evidence, BASE, G, OUT, dev
tag, pi = sys.argv[1], torch.as_tensor(np.load(OUT / f'tpi_{sys.argv[2]}.npy')).to(dev); bins = [0, .1, .25, .5, .75, .9, .95, .99, .999, 1.01]
i, j = torch.where(pi[:G, :G] > .99); print('links', len(i), 'percentile bins', bins)
for r in [f'mice{m}_{s}' for m in (1, 2) for s in range(1, 5)]:
    S = evidence(RT(r, tag), BASE.exp())[:G, :G]; p = (S[i] < S[i, j][:, None]).float().mean(1).cpu().numpy(); x = S[i, j].cpu().numpy()
    print(r, 'in fit' if r[-1] in '123' else 'HELD  ', (np.histogram(p, bins)[0] / len(p)).round(3), 'evidence deciles', np.percentile(x, [10, 30, 50, 70, 90]).round(1), flush=True)
