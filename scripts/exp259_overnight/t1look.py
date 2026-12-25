import sys, numpy as np
D = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp259_overnight/'
z = np.load(D + (sys.argv[1] if len(sys.argv) > 1 else 't1seq') + '.npz')
e, b = z['ev'], z['belief']
s = e.sum(1)
print('places', len(s), 'start', int(z['start']))
print('evidence per step, percentiles 1 5 10 25 50 75 90', np.percentile(s, [1, 5, 10, 25, 50, 75, 90]).round(1))
for lo in range(0, len(s), 400):
    q = s[lo:lo + 400]
    print(f'{lo:5d}: median {np.median(q):5.1f}, weak steps (< 3) {np.mean(q < 3):.3f}, negative {np.mean(q < 0):.3f}, belief in one trial mouse 1 {b[lo:lo+400, :4].max(2).mean():.2f} mouse 2 {b[lo:lo+400, 4:].max(2).mean():.2f}')
w = np.flatnonzero(s[:6000] < 3)
r = np.split(w, np.flatnonzero(np.diff(w) > 1) + 1)
print('weak stretches before place 6000:', len(r), 'length counts', np.bincount([len(q) for q in r])[:12])
