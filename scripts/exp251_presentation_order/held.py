# External check: links found from sessions 1-3 (both mice), scored on raw, never-used session-4 evidence.
import sys
import numpy as np
from em import rec, G, ROW
if __name__ == '__main__':
    tag, tests = sys.argv[1], sys.argv[2:]
    np.save('pi_flat.npy', np.full((G, G), ROW / G, np.float32)); p = np.load(f'pi_{tag}.npy'); D = 0
    for r in tests:
        S = rec((r, 'flat')); np.fill_diagonal(S, np.nan); S -= np.nanmean(S, 1, keepdims=True); S -= np.nanmean(S, 0, keepdims=True); D = D + S
    np.fill_diagonal(D, -99)
    print('held-out raw evidence from', tests)
    for lo, hi in ((.95, 1.01), (.8, .95), (.5, .8), (.2, .5), (.05, .2)):
        g, h = np.where((p >= lo) & (p < hi)); f = (D[g] < D[g, h][:, None]).mean(1); b = (D[h] < D[h, g][:, None]).mean(1)
        print(f'  link prob {lo:.2f}-{min(hi,1):.2f}: n={len(g):5d} held-out evidence {D[g,h].mean():+.2f} (reversed {D[h,g].mean():+.2f}) | percentile {f.mean()*100:.1f} (reversed {b.mean()*100:.1f}) | top1% {np.mean(f>.99)*100:.1f}%')
