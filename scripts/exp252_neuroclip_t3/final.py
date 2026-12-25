"""EXP252: posteriors for the real Task 3 test trials. Weights come from held-out repeat 3 of the training data; no test labels exist.

  python final.py OUTNAME expert+expert+... [--proxy EXPERT+EXPERT]
Experts as in fuse4.py; a saved NeuroCLIP name such as anscombe_mg_sd0 maps to its deploy.py scores on the test side.
--proxy adds the published v10 image of each trial as evidence. Its weight is learned on held-out trials from the images that
the PROXY decoder would have output there, because v10 has no held-out outputs. Reported alongside: how strongly the v10 images
agree with the other experts on the test trials, next to how strongly the proxy images do on held-out trials.
"""
import sys
import numpy as np, torch
from nc import N, OUT, pictures
from fuse4 import M, PUB, expert, fit, sink, util, image_evidence, lsm, pics

pix = (pictures()[0] >= 128).astype('f4')


def test_expert(name, m):
    if name.startswith(('e70', 'cnn')): return expert(name, m, 'test')
    full = ','.join(n.replace('anscombe', 'anscombe_test').replace('pow75', 'pow75_test').replace('cross', 'cross_test') for n in name.split(','))
    return expert(full, m)


def ids_of(m, j):
    return np.load(PUB / f'test_{m}_{j}.npz')['ids'].astype(str)


def v10_images(m, j, _={}):
    if not _: _['x'] = np.load(OUT / 't3_test_images.npz')['v10']
    return _['x'][[int(s.split('pic')[1]) for s in ids_of(m, j)]].astype('f4') / 255


def kind(m, j):
    return np.load(OUT / 'v10_t3_kind.npz')['glyph'][[int(s.split('pic')[1]) for s in ids_of(m, j)]]


def main():
    name, names = sys.argv[1], sys.argv[2].split('+'); proxy = sys.argv[sys.argv.index('--proxy') + 1].split('+') if '--proxy' in sys.argv else None; u = util()
    for m in M:
        full = OUT / f'test3_{m}_anscombe.npz'                      # test rows must be in the same order for every expert
        if full.exists():
            with np.load(full) as z: assert all((z['ids'][j] == ids_of(m, j)).all() for j in range(4))
        E = [torch.stack(x) for x in zip(*[expert(n, m) for n in names])]
        if proxy:
            if proxy[0].startswith('pics:'): I = [pics(proxy[0][5:], m, j) for j in range(4)]
            else:
                Q = [torch.stack(x) for x in zip(*[expert(n, m) for n in proxy])]; w = fit(Q); im = [pix[(sink(torch.tensordot(w.float(), q, 1)) @ u.T).argmax(1).numpy()] for q in Q]; I = [image_evidence(x) for x in im]
            base = fit(E); ag = lambda e, i: [float((torch.softmax(torch.tensordot(base.float(), e, 1), 1) * i[k]).sum(1).mean() - i[k].mean()) for k in ((1, 5) if len(i) > 4 else (1,))]; agree = np.mean([ag(e, i) for e, i in zip(E, I)], 0); E = [torch.cat([e, i]) for e, i in zip(E, I)]
        w = fit(E); T = [torch.stack(x) for x in zip(*[test_expert(n, m) for n in names])]
        if proxy:
            V = [image_evidence(v10_images(m, j), ~kind(m, j) if proxy[0].startswith('pics:') else None) for j in range(4)]; av = np.mean([ag(e, i) for e, i in zip(T, V)], 0)
            print(m, 'agreement of image evidence with the other experts: proxy on held-out', agree.round(3), '| v10 on test', av.round(3)); T = [torch.cat([e, i]) for e, i in zip(T, V)]
        for j in range(4):
            p = sink(torch.tensordot(w.float(), T[j], 1)); np.save(OUT / f'post_{name}_{m}_{j}.npy', p.numpy().astype('f2'))
            print(m, j, 'mean max posterior', round(float(p.amax(1).mean()), 4), 'held-out', round(float(sink(torch.tensordot(w.float(), E[j], 1)).amax(1).mean()), 4), flush=True)
        print(m, 'weights', w.numpy().round(3).tolist(), flush=True)


if __name__ == '__main__':
    main()
