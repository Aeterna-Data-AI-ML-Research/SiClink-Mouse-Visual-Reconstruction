"""Borrow response evidence from characters with matching Unicode radical and stroke count."""
import hashlib
import io
import json
import zipfile
from functools import lru_cache

import numpy as np

from scripts.exp80_unseen_experts import FONT_RUN, OUT, RUNS, load_paths, run, sources, weights
from siclink.validation import make_fold_splits

ASSET = RUNS.parent/'.cache_tmp/Unihan-17.0.0.zip'


@lru_cache(maxsize=1)
def dictionary():
    records = {}
    with zipfile.ZipFile(ASSET) as archive, archive.open('Unihan_IRGSources.txt') as raw:
        for line in io.TextIOWrapper(raw,encoding='utf-8'):
            if '\tkRSUnicode\t' in line:
                code, _, variants = line.rstrip().split('\t')
                radical, strokes = variants.split()[0].split('.')
                records[int(code[2:],16)] = (radical,int(strokes))
    return records


def metadata(codes):
    rows = [dictionary()[int(c)] for c in codes]
    return np.array([r for r,s in rows]), np.array([s for r,s in rows])


def structure(kernel, known, unknown):
    train = np.arange(len(known))
    targets = np.arange(len(unknown))
    baseline = weights(kernel,train,targets).astype('f')
    radicals, strokes = metadata(np.r_[known,unknown])
    shuffled = np.random.default_rng(80).permutation(radicals)
    result = []
    for labels, use_strokes in ((shuffled,False),(radicals,False),(radicals,True)):
        values = {}
        for key, r in (('K_tt',train),('K_ct',len(train)+targets)):
            matches = (labels[r,None] == labels[None,train]).astype('d')
            if use_strokes:
                diff = strokes[r,None]-strokes[None,train]
                matches *= np.exp(-diff**2/8) * kernel[key]
            values[key] = kernel[key] + .35*matches
        result.append(weights(values,train,targets).astype('f'))
    return baseline,result


if __name__=='__main__':
    paths = load_paths()
    demo = np.load(paths.demo/'train/pictures.npz')['images'].astype('f')/255
    feats = demo.reshape(len(demo),-1)[:,::8]
    kernel = dict(K_tt=feats[:3] @ feats[:3].T, K_ct=feats[3:4] @ feats[:3].T)
    control, new = structure(kernel,list(map(ord,'花草茶')),[ord('苗')])
    assert all(np.isfinite(x).all() for x in [control,*new])
    (OUT/'unihan_source.json').write_text(json.dumps(dict(version='17.0.0',license='Unicode-3.0',
        url='https://www.unicode.org/Public/17.0.0/ucd/Unihan.zip',
        sha256=hashlib.sha256(ASSET.read_bytes()).hexdigest()),indent=2))
    root = paths.official
    images=np.load(root/'train/pictures.npz')['images']
    codes=np.load(FONT_RUN/'mapping.npz')['code']
    assert all(int(c) in dictionary() for c in codes)
    entries=json.loads((root/'catalog.json').read_text())['blocks']
    config=json.loads((RUNS/'exp79_font_raster'/'high_resolution'/'config.json').read_text())['config']
    groups = [*enumerate(sources(images),4), *[(f,s.unseen_targets) for f,s in enumerate(make_fold_splits(images,seed=0)[:2])]]
    for f,ids in groups:
        run(f,images,ids,root,entries,codes,config,structure)
