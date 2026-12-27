# leak check: drawings of the 343 check characters against the right images and against the images of other characters (official OCF); and drawings made from responses that were exchanged between characters are worth nothing
import numpy as np, sys
sys.path.insert(0, '/workspace/siclink/scripts/exp260_task4')
import ocfdiff
T = '/tmp/siclink260/'
img = np.load(T + 'poolo.npz')['images']
rng = np.random.default_rng(0)
for m in ('mice1', 'mice2'):
    d = np.load(T + f'd_{m}_6_w0xtV.npz')
    x, h = d['held'].astype('f4'), d['held_ids']
    y = (img[h] >= 128).astype('f4')
    x = np.round(x * 255) / 255
    o = ocfdiff.fast(x.astype('f4'), y)
    p = [ocfdiff.fast(x.astype('f4'), y[np.roll(rng.permutation(len(y)), 0)]) for _ in range(5)]
    print(m, 'right images %.2f +- %.2f' % (o.mean(), o.std() / len(o)**.5), '| images of other characters, five random orders:', ' '.join('%.2f' % q.mean() for q in p), '| drawing better than for a random other character in %.1f%%' % (100 * np.mean([o > q for q in p])))
