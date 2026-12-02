"""Package validated Task 1 rasters by remapping the previously submitted images."""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import zipfile

import numpy as np
from PIL import Image

from scripts.exp79_font_raster import FONT_RUN, OUT, published, render
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT
from sources.kaggle_submission_adapter.convert_to_kaggle import convert


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess(out):
    runs = OUT.parent
    folds = [json.loads((out / f'fold{i}.json').read_text()) for i in range(6)]
    candidates, controls, glyph_sets = [], [], []
    for f in (4, 5):
        with np.load(out/f'fold{f}.npz') as z:
            order = np.argsort(z['truth'], axis=1)
            candidates.extend(np.take_along_axis(z['candidate'], order, axis=1).mean(0))
            controls.extend(np.take_along_axis(z['base'], order, axis=1).mean(0))
            glyph_sets.append(z['ids'])
    assert not np.intersect1d(*glyph_sets).size
    paired = paired_sample_bootstrap_z(candidates, controls, seed=79)
    assert min(f['delta_mean'] for f in folds) > 0 and paired['z'] >= 2.5
    champion = json.loads((runs/'autoresearch/CHAMPION.json').read_text())
    previous = json.loads((runs/'exp70_union_reranker/promotion_gate.json').read_text())
    gate = []
    for f in (0, 1):
        thresholds = [max([champion['floors'][f'fold{f}'][task]] +
                      [v[f'fold{f}'] or v['ocf_2fold'] for k,v in champion['slots'].items()
                       if k.startswith(f'{task}/')]) for task in ('S1','S2','S3')]
        t2 = json.loads((runs/'exp76_supervised_match'/f't2_f{f}.json').read_text())['ocf']
        scores = [folds[f]['ocf'], t2, previous[f]['scores'][2]]
        delta = float(np.mean(scores) - max(np.mean(thresholds), champion['equal_mean_2fold']))
        # Same conservative bound used for the exp76 release.
        z = delta / ((100/np.sqrt(339) + 200/np.sqrt(2407))/3)
        assert np.all(np.array(scores) >= thresholds) and delta >= .30 and z >= 2.5
        gate.append(dict(fold=f, scores=scores, equal_mean=float(np.mean(scores)), delta=delta, z_lower=z))
    return gate, paired


def png_bytes(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format='PNG')
    return buf.getvalue()


def csv_payloads(path):
    with zipfile.ZipFile(path) as z, z.open('submission.csv') as entry:
        rows = csv.DictReader(io.TextIOWrapper(entry))
        result = {row['sample_id']: row['prediction'] for row in rows}
        assert rows.fieldnames == ['sample_id', 'prediction'] and len(result) == 30200
        return result


def main(text_file):
    assert ALLOW_KAGGLE_SUBMIT is False
    out = OUT/'high_resolution'
    gates, paired = assess(out)
    config = json.loads((out/'config.json').read_text())['config']
    parent = OUT.parent.parent/'submissions/exp76_supervised_match'
    receipt = json.loads((OUT.parent/'exp76_supervised_match/kaggle_receipt.json').read_text())
    assert digest(parent/'kaggle_submission.zip') == receipt['sha256']
    dest = parent.parent/'exp79_task1_raster'
    assert not dest.exists()
    chars = re.search(r'^CAND_CHARS = "([^"]+)"', text_file.read_text(), re.M).group(1)
    assert len(set(chars)) == len(chars) == 340
    codes = list(map(ord, chars))
    reference = published(codes)
    replacement = np.uint8(render(codes, config) >= 128)*255
    by_pixels = {pixels.tobytes(): i for i, pixels in enumerate(reference)}
    assert len(by_pixels) == 340
    changed = 0
    expected = {}
    with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
        folder = Path(directory)
        with zipfile.ZipFile(parent/'submission.zip') as source, zipfile.ZipFile(
                folder/'submission.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
            for name in source.namelist():
                data = source.read(name)
                if name.startswith('task1/') and name.endswith('.png'):
                    with Image.open(io.BytesIO(data)) as img:
                        assert img.mode == 'L' and img.size == (64,64)
                        index = by_pixels[img.tobytes()]
                    expected[Path(name).stem] = index
                    if not np.array_equal(reference[index], replacement[index]):
                        data = png_bytes(replacement[index])
                        changed += 1
                archive.writestr(name, data)
        assert len(expected) == 2720
        csv_zip = folder/'kaggle_submission.zip'
        assert convert(folder/'submission.zip', csv_zip) == 30200
        old, new = csv_payloads(parent/csv_zip.name), csv_payloads(csv_zip)
        assert old.keys() == new.keys()
        for key, payload in new.items():
            if key in expected:
                with Image.open(io.BytesIO(base64.b64decode(payload))) as img:
                    assert img.mode == 'L' and img.size == (64,64)
                    np.testing.assert_array_equal(np.asarray(img), replacement[expected[key]])
            else:
                assert old[key] == payload
        lock = dict(version=dest.name, config=config, candidate_characters=chars,
                    source_type='User-supplied 39.449 notebook character bank',
                    font_sha256=digest(FONT_RUN.parent.parent/'.cache_tmp/fonts/NotoSansSC-Regular.otf'),
                    sha256=digest(csv_zip), parent_sha256=receipt['sha256'], changed_task1=changed,
                    task_rows=[2720,5496,21984], uploaded=False, champion_gate=gates,
                    rendered_groups_paired=paired)
        (folder/'LOCK.json').write_text(json.dumps(lock, indent=2, ensure_ascii=False))
        folder.rename(dest)
    print(dest, changed, lock['sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('notebook_text', type=Path)
    main(parser.parse_args().notebook_text)
