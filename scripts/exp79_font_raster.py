"""Estimate the glyph rasterizer on source-only pixels and score fixed decoded choices."""
import json

import numpy as np
from PIL import Image

from scripts.exp56_render_transfer import OUT as FONT_RUN, gray, sources, tile
from scripts.exp77_exact import batch_score
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT = FONT_RUN.parent / 'exp79_font_raster'


def raster(glyph, side, method, center):
    canvas = Image.new('L', (side, side))
    offset = int(center == 'ceil')
    canvas.paste(glyph, ((side - glyph.width + offset)//2, (side - glyph.height + offset)//2))
    return np.asarray(canvas.resize((64, 64), Image.Resampling[method]))


def render(codes, config):
    side, size, method, center = config
    return np.stack([raster(tile(chr(c), size, 1), side, method, center) for c in codes])


def error(pred, truth):
    return float(np.abs(pred.astype(np.int16) - truth.astype(np.int16)).mean())


def fit(codes, images, fit_ids, confirm_ids):
    # Original grayscale edges carry information about the antialiasing filter.
    candidates = []
    for side in (64, 96, 100, 128, 192, 200, 224, 256, 320, 384, 400, 448, 500, 512, 640, 768, 800, 1000, 1024):
        nominal = round(side * 51.125/64)
        for size in range(nominal-1, nominal+2):
            glyphs = [tile(chr(c), size, 1) for c in codes[fit_ids]]
            for method in ('LANCZOS', 'BICUBIC', 'BOX'):
                for center in ('floor', 'ceil'):
                    pred = np.stack([raster(g, side, method, center) for g in glyphs])
                    candidates.append((error(pred, images[fit_ids]), (side, size, method, center)))
    shortlist = sorted(candidates)[:8]
    ranks = sorted((error(render(codes[confirm_ids], config), images[confirm_ids]), config)
                   for _, config in shortlist)
    return ranks[0][1], {'screen': shortlist, 'selection': ranks}


def published(codes):
    return np.stack([np.uint8(gray(tile(chr(c), 51.125, 16), 16) >= 127.5)*255 for c in codes])


def evaluate(fold, ids, codes, images, config, out=OUT):
    truth_bank = np.uint8(images[ids] >= 128)*255
    original = published(codes[ids])
    proposal = np.uint8(render(codes[ids], config) >= 128)*255
    row_indices, decisions, archived = [], [], []
    for mouse in ('mice1','mice2'):
        if fold >= 4:
            file = FONT_RUN / f'published_f{fold}_{mouse}.npz'
        else:
            file = FONT_RUN.parent / 'exp44_unseen_utility' / f't0.22_f{fold}_{mouse}.npz'
        with np.load(file) as data:
            lookup = {value: i for i, value in enumerate(ids)}
            truth = np.array([lookup[t] for t in data['truth']])
            choices = data['pred'] if fold >= 4 else np.array([lookup[c] for c in data['pred']])
            if fold >= 4:
                archived.append(data['scores'])
        assert len(choices) == (4 if fold >= 4 else 3)*340 and len(ids) == 340
        row_indices.append(truth.reshape(-1, 340))
        decisions.append(choices.reshape(-1, 340))
    truth = np.concatenate(row_indices)
    choice = np.concatenate(decisions)
    np.testing.assert_array_equal(np.sort(truth, axis=1), np.broadcast_to(np.arange(340), truth.shape))
    pairs, inverse = np.unique(np.column_stack((choice.ravel(), truth.ravel())), axis=0, return_inverse=True)
    base_cache = OUT / f'fold{fold}.npz'
    if out != OUT and base_cache.exists():
        with np.load(base_cache) as ref:
            np.testing.assert_array_equal(ref['truth'], truth)
            np.testing.assert_array_equal(ref['choice'], choice)
            base = ref['base']
    else:
        observed = batch_score(original[pairs[:, 0]], truth_bank[pairs[:, 1]])
        base = observed[inverse].reshape(truth.shape)
    observed = batch_score(proposal[pairs[:, 0]], truth_bank[pairs[:, 1]])
    new = observed[inverse].reshape(truth.shape)
    order = np.argsort(truth, axis=1)
    a, b = [np.take_along_axis(np.array(values), order, axis=1).mean(0) for values in (new, base)]
    if archived:
        np.testing.assert_allclose(b[np.argsort(ids)], np.mean(archived, axis=0), atol=1e-5)
        ref = json.loads((FONT_RUN / f'published_f{fold}.json').read_text())
        np.testing.assert_allclose(np.mean(base), ref['ocf'], atol=1e-5)
    exact_rows = (proposal == truth_bank).all(axis=(1,2))
    result = dict(fold=fold, queries=choice.size, base=float(b.mean()), ocf=float(a.mean()),
                  exact_rasters=int(exact_rows.sum()), wrong_pixels=int((proposal!=truth_bank).sum()),
                  base_wrong_pixels=int((original!=truth_bank).sum()),
                  **paired_sample_bootstrap_z(a, b, seed=79+fold))
    np.savez_compressed(out / f'fold{fold}.npz', ids=ids, truth=truth, choice=choice, base=base, candidate=new)
    (out / f'fold{fold}.json').write_text(json.dumps(result, indent=2))
    print(fold, result, flush=True)


if __name__ == '__main__':
    paths = load_paths()
    demo = np.load(paths.demo/'train/pictures.npz')['images']
    trial = render([ord('木')], (256, 204, 'LANCZOS', 'floor'))
    assert trial.shape[1:] == demo.shape[1:] and batch_score(trial, demo[:1]).shape == (1,)
    images = np.load(paths.official/'train/pictures.npz')['images']
    codes = np.load(FONT_RUN/'mapping.npz')['code']
    groups = [s.unseen_targets for s in make_fold_splits(images, seed=0)] + sources(images)
    pool = np.setdiff1d(np.arange(len(images)), np.concatenate(groups))
    source = np.random.default_rng(79).permutation(pool)
    fit_ids, select_ids, check_ids = source[:16], source[16:112], source[112:240]
    config, results = fit(codes, images, fit_ids, select_ids)
    pred = render(codes[check_ids], config)
    results.update(config=config, grayscale_mae_check=error(pred, images[check_ids]),
                   exact_grayscale_check=int((pred == images[check_ids]).all((1,2)).sum()),
                   exact_binary_check=int(((pred >= 128) == (images[check_ids] >= 128)).all((1,2)).sum()))
    (OUT/'config.json').write_text(json.dumps(results, indent=2))
    print('source-only raster fit', config, results['grayscale_mae_check'], results['exact_binary_check'], flush=True)
    for fold in (4,5,0,1,2,3):
        evaluate(fold, groups[fold], codes, images, config)
