"""EXP263: does any trial appear twice in the released files (same spikes of the same units)? A hidden Task 3 trial that also sits, labelled, in another file would explain exact scores.
Every trial of every released file (official, demo, Task 4) is hashed: its spike times and units. Reads the files only; nothing is fed back.     usage: dups.py"""
import glob, hashlib, collections
import numpy as np
roots = ['/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset', '/Volumes/pics/kaggle/SiClink/Untitled/data/demo_dataset']
files = sorted(sum([glob.glob(r + '/**/*.npz', recursive=True) for r in roots], []))
extra = sorted(glob.glob('/Volumes/pics/kaggle/SiClink/Untitled/data/**/task4/**/*.npz', recursive=True) + glob.glob('/Volumes/pics/kaggle/SiClink/Untitled/data/**/session6*.npz', recursive=True))
files = files + [f for f in extra if f not in files]
seen = collections.defaultdict(list)
tot = 0
for f in files:
    z = np.load(f, allow_pickle=True)
    if 'trial_ptr' not in z.files:
        print('   skipped (no trials):', f.split('data/')[-1], z.files[:6]); continue
    tp, s, u = z['trial_ptr'], z['spike_samples'].astype('<i4'), z['unit_index'].astype('<i4')
    n = len(tp) - 1
    short = f.split('data/')[-1]
    for i in range(n):
        a, b = tp[i], tp[i + 1]
        if b - a < 20:
            continue
        h = hashlib.blake2b(s[a:b].tobytes() + u[a:b].tobytes(), digest_size=12).digest()
        seen[h].append((short, i))
    tot += n
    print(f'   {short}: {n} trials', flush=True)
d = {h: v for h, v in seen.items() if len(v) > 1}
print(f'{len(files)} files, {tot} trials; trials that appear more than once: {sum(len(v) for v in d.values())} in {len(d)} sets')
pairs = collections.Counter()
for v in d.values():
    fs = sorted(set(x[0] for x in v))
    pairs[' <-> '.join(fs)] += 1
for k, v in pairs.most_common(30):
    print(f'   {v:6d} sets: {k}')
