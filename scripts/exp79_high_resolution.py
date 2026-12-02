"""Extend source-only rasterizer selection past the original canvas-size boundary."""
import json

import numpy as np

from scripts.exp79_font_raster import FONT_RUN, OUT, error, evaluate, load_paths, make_fold_splits, render, sources


def main():
    out = OUT / 'high_resolution'
    out.mkdir(exist_ok=True)
    paths = load_paths()
    demo = np.load(paths.demo / 'train/pictures.npz')['images']
    assert render([ord('木')], (2000, 1600, 'LANCZOS', 'floor')).shape == demo[:1].shape
    images = np.load(paths.official / 'train/pictures.npz')['images']
    codes = np.load(FONT_RUN / 'mapping.npz')['code']
    groups = [s.unseen_targets for s in make_fold_splits(images, seed=0)] + sources(images)
    source_ids = np.random.default_rng(79).permutation(np.setdiff1d(np.arange(len(images)), np.concatenate(groups)))
    selection, confirmation = source_ids[240:256], source_ids[300:428]
    candidates = []
    for side in (1024, 1250, 1280, 1536, 1600, 1920, 2000, 2048, 2400, 2500, 2560, 3000, 3200, 3840, 4000, 4096):
        size = round(.8*side)
        cfg = (side, size, 'LANCZOS', 'floor')
        candidates.append((error(render(codes[selection], cfg), images[selection]), cfg))
    _, config = min(candidates)
    ref = images[confirmation]
    raster = render(codes[confirmation], config)
    config_result = dict(config=config, selection=sorted(candidates),
                         grayscale_mae_check=error(raster, ref),
                         exact_binary_check=int(((raster >= 128) == (ref >= 128)).all((1,2)).sum()))
    (out/'config.json').write_text(json.dumps(config_result, indent=2))
    print('selected', config, 'confirmed', config_result['grayscale_mae_check'], flush=True)
    for fold in (4,5,0,1,2,3):
        evaluate(fold, groups[fold], codes, images, config, out)


if __name__ == '__main__':
    main()
