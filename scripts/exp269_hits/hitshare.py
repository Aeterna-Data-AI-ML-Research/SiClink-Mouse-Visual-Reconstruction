"""EXP269: for the real shapes with a clearly leading candidate (hits.py, lead 5 or more): what share of the samples of the belief IS that picture, and what share are its near relatives
(ink overlap above .5)? Beliefs: the one behind the entry of Dec 27 and r7 (added kinds x4).   A diagnosis, nothing is fed back.   usage: hitshare.py tag1,tag2"""
import sys
import numpy as np
h = np.load('/tmp/siclink262/hits_mice1.npz'); s, tr, lead, src = h['shape'], h['truth'].astype(bool), h['lead'], h['src']; o = np.argsort(-lead)
names = ['practice', 'structure', 'rare', 'joined', 'joined']
for tag in sys.argv[1].split(','):
    z = np.load(f'/tmp/siclink260/states_{tag}_mice1.npz'); im, idx = z['images'], z['idx']; ex, nr = [], []
    for a, sh in enumerate(s):
        u, c = np.unique(idx[sh], return_counts=True); b = im[u] >= 128; x = (b & tr[a]).sum((1, 2)); ov = x / (b.sum((1, 2)) + tr[a].sum() - x)
        ex.append(c[ov > .97].sum() / c.sum()); nr.append(c[ov > .5].sum() / c.sum())
    ex, nr = np.array(ex), np.array(nr)
    print(f'belief {tag}: the leading picture itself holds on average {ex.mean():.2f} of the samples (lead 8+: {ex[lead >= 8].mean():.2f}), it and its near relatives {nr.mean():.2f}; shapes where it holds more than half: {int((ex > .5).sum())} of {len(s)}')
    print('   per shape lead:source:itself/with relatives  ' + ' '.join(f'{lead[i]:.0f}:{names[src[i]][:4]}:{ex[i]:.2f}/{nr[i]:.2f}' for i in o))
