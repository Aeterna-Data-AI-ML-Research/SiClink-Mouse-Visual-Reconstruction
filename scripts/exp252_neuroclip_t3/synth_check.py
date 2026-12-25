"""Agreement and speed of the shift-only OCF against the full scorer, on random glyph pairs and blurred images."""
import time, numpy as np, torch
from synth import fast_ocf, pix, score, DEV, N
r = np.random.default_rng(0); i, j = r.integers(0, N, (2, 384)); full = score(i, j, 128); q = torch.as_tensor(pix[i], device=DEV); t = torch.as_tensor(j, device=DEV)[:, None]
with torch.no_grad(): f = torch.cat([fast_ocf(q[k:k+64], t[k:k+64]) for k in range(0, 384, 64)])[:, 0].cpu().numpy(); s = float(fast_ocf(q[:8], torch.as_tensor(i[:8], device=DEV)[:, None]).min())
print('full mean', full.mean().round(2), 'fast mean', f.mean().round(2), 'corr', np.corrcoef(full, f)[0, 1].round(3), 'identical images score', round(s, 3))
x = q[:16].clone().requires_grad_(True); y = t[:96].reshape(16, 6); fast_ocf(x, y).mean().backward(); torch.mps.synchronize(); t0 = time.time()
for _ in range(8): fast_ocf(x, y).mean().backward()
torch.mps.synchronize(); print('train speed', round(8 * 96 / (time.time() - t0)), 'pairs/s while sharing the GPU')
