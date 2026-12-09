"""EXP180: Task-3 beyond-bank Bayes output (diagnostic, decode/output side only).

Question: the shipped T3 decode emits the bank glyph that maximises expected OCF
(per-row MBR on the exp70 `revised` posterior). Posteriors are very diffuse
(median max-p ~0.045), so the Bayes-optimal *image* need not be a bank glyph.
Do crisp non-bank images built from the posterior (thresholded posterior-weighted
ink consensus, MBR glyph pruned/augmented by consensus support, 1-px morphology)
score higher actual OCF than the MBR glyph?

Inputs: cached exp70 `revised` posteriors written by EXP166 (control asserted
equal to the shipped exp70 predictions). No model is retrained.

Protocol: random row subset per (fold, mouse) (default 900 of 7,224), PNG-parity
OCF vs truth for every arm; paired glyph-level bootstrap vs the MBR control; Δ
binned by the MBR expected utility so a gate can be chosen on fold 0 and read
once on fold 1. Output: runs/exp180_t3_beyond_bank/ (gitignored).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context

import numpy as np
from scipy import ndimage

from scripts.run_exp166_t3_hungarian import CACHE as C166, EXP70, fold_context, decode_mbr
from scripts.exp70_union_reranker import RUNS, paired_sample_bootstrap_z

OUT = RUNS / 'exp180_t3_beyond_bank'
KS = (8, 32, 128)
TS = (0.2, 0.3, 0.4, 0.5, 0.6)
CROSS = ndimage.generate_binary_structure(2, 1)


def _score_chunk(args):
    pred, gt = args
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    from siclink.metrics import eval_ocf_uint8
    return eval_ocf_uint8(pred, gt)


def score_many(pred, gt, workers):
    chunks = [(pred[i:i + 32], gt[i:i + 32]) for i in range(0, len(pred), 32)]
    with get_context('spawn').Pool(workers) as pool:
        return np.concatenate(pool.map(_score_chunk, chunks)).astype(np.float32)


def consensus(p_row, binpix, k):
    top = np.argpartition(-p_row, k)[:k]
    w = p_row[top] / p_row[top].sum()
    return np.tensordot(w, binpix[top], axes=1)          # float map in [0, 1]


def arms_for_row(p_row, e_row, binpix):
    """Return dict arm -> uint8 image for one query row."""
    mbr = int(np.argmax(e_row))
    g = binpix[mbr].astype(bool)
    out = {'mbr': g, 'top1': binpix[int(np.argmax(p_row))].astype(bool)}
    maps = {k: consensus(p_row, binpix, k) for k in KS}
    for k, m in maps.items():
        for t in TS:
            out[f'c{k}_t{t:g}'] = m >= t
    m = maps[32]
    out['mbr_and_s.1'] = g & (m >= 0.1)
    out['mbr_and_s.2'] = g & (m >= 0.2)
    out['mbr_or_s.5'] = g | (m >= 0.5)
    out['mbr_ero'] = ndimage.binary_erosion(g, CROSS)
    out['mbr_dil'] = ndimage.binary_dilation(g, CROSS)
    imgs = {a: (v.astype('B') * 255) for a, v in out.items()}
    for a, v in list(imgs.items()):
        if not v.any():                                   # never emit blank: fall back to MBR
            imgs[a] = imgs['mbr']
    imgs['soft32'] = np.clip(np.round(m * 255), 0, 255).astype('B')   # grayscale check (haze)
    return imgs, mbr


def run_fold(f, n_rows, workers, seed):
    ctx = fold_context(f)
    n, ids, pix = ctx['n'], ctx['ids'], ctx['pix']
    binpix = (pix[ids] >= 128).astype(np.float32)        # bank-local crisp ink
    res = {}
    for mouse in ('mice1', 'mice2'):
        t0 = time.time()
        with np.load(C166 / f'revised_f{f}_{mouse}.npz') as z:
            revised = z['revised']                        # (3, n, n)
        rng = np.random.default_rng(seed + f * 10 + int(mouse[-1]))
        rows = np.sort(rng.choice(3 * n, size=n_rows, replace=False))
        imgs, feats, mbr_idx = {}, [], []
        for r in rows:
            b, j = divmod(int(r), n)
            p = revised[b, j].astype(np.float64)
            e = ctx['utility'] @ p                           # E[OCF] of each bank glyph
            im, mbr = arms_for_row(p, e, binpix)
            for a, v in im.items():
                imgs.setdefault(a, []).append(v)
            srt = np.sort(p)[::-1]
            feats.append((srt[0], srt[1], -(p * np.log(p + 1e-30)).sum(), e[mbr]))
            mbr_idx.append(mbr)
        truth = pix[ids[rows % n]]
        with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:     # control must equal shipped exp70
            np.testing.assert_array_equal(ids[np.array(mbr_idx)], z['pred'][rows])
            shipped = z['score'][rows]
        scores = {}
        for a, v in imgs.items():
            scores[a] = score_many(np.stack(v), truth, workers)
        np.testing.assert_allclose(scores['mbr'], shipped, atol=1e-3)
        feats = np.array(feats)
        np.savez_compressed(OUT / f'f{f}_{mouse}.npz', rows=rows, feats=feats,
                            **{f'score_{a}': s for a, s in scores.items()})
        res[mouse] = (scores, feats)
        print(f'f{f} {mouse} ({time.time() - t0:.0f}s) mbr {scores["mbr"].mean():.3f} best:',
              sorted(((round(float(s.mean() - scores['mbr'].mean()), 3), a)
                      for a, s in scores.items()), reverse=True)[:6], flush=True)
    return res


def summarise(f, res, edges=None):
    arms = list(res['mice1'][0])
    allf = np.concatenate([res[m][1] for m in res])
    if edges is None:
        edges = np.quantile(allf[:, 3], [0.25, 0.5, 0.75])
    rep = {'edges_Emax': [float(x) for x in edges], 'arms': {}}
    for a in arms:
        ent = {}
        for m in res:
            s, c = res[m][0][a], res[m][0]['mbr']
            ent[m] = dict(delta=float(s.mean() - c.mean()), **paired_sample_bootstrap_z(s, c, seed=180 + f))
        s = np.concatenate([res[m][0][a] for m in res])
        c = np.concatenate([res[m][0]['mbr'] for m in res])
        ent['both'] = dict(delta=float(s.mean() - c.mean()), **paired_sample_bootstrap_z(s, c, seed=180 + f))
        q = np.digitize(allf[:, 3], edges)
        ent['by_Emax_quartile'] = [float((s - c)[q == i].mean()) for i in range(4)]
        rep['arms'][a] = ent
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--rows', type=int, default=900)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    edges = None
    for f in args.folds:
        res = run_fold(f, args.rows, args.workers, seed=180)
        rep = summarise(f, res, edges)
        edges = rep['edges_Emax'] if edges is None else edges  # fold-0 bins reused on fold 1
        (OUT / f'f{f}.json').write_text(json.dumps(rep, indent=2))
        top = sorted(((v['both']['delta'], a) for a, v in rep['arms'].items()), reverse=True)[:8]
        print(f'f{f} summary (Δ vs MBR, both mice):', [(a, round(d, 3)) for d, a in top], flush=True)
        for d, a in top[:4]:
            print('   ', a, 'by Emax quartile', np.round(rep['arms'][a]['by_Emax_quartile'], 3).tolist(),
                  'z', round(rep['arms'][a]['both'].get('z', float('nan')), 2), flush=True)


if __name__ == '__main__':
    main()
