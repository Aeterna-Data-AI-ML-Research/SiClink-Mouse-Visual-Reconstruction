"""Export validated CPU decoder functions and the official converter into a standalone notebook."""
import argparse
import base64
import hashlib
import inspect
import json
from pathlib import Path
import re

from scripts.exp32_promoted import (prepare_stimuli,latency_features,refine_unseen,predict_recordings,
                                      read_recording,predict_catalog)
from scripts.exp32_gaussian import signed_templates,GaussianEncoder,add_evidence
from scripts.exp32_day_mixture import source_weights,evidence
from scripts.exp32_session_transport import cross_repeat_covariance
from scripts.exp32_expected_ocf import posterior
from scripts.exp40_visual_features import jaccard,pair_features
from scripts.exp40_portable import forest_prediction,pair_utility_matrix,corrected_utility
from scripts.exp32_template_stack import Mixing,project_simplex
from scripts.exp32_glyph_banks import edge_maps
from scripts.exp39_spatial_evidence import operator,spatial_operators,stacked,SpatialEvidence
from scripts.exp32_radicals import patch_similarity,RadicalAtlas
from scripts.exp32_latency import align
from scripts.exp50_temporal_filters import time_bank,time_components,project,score_time
from scripts.run_exp32_overnight import rich_features,make_kernel
from scripts.run_exp29_gain39_timing import gain_ll
from siclink.exp28_krr_assign.features import glyph_features,sqdist,assign,krr,krr_half,reliability,WINDOWS
from siclink.exp28_krr_assign.baseline import load_block
from siclink.paths import find_repo_root


def build(attachment):
    repo=find_repo_root()
    text=attachment.read_text()
    encoded=re.search(r'^CAND_BITS = "([A-Za-z0-9+/=]+)"',text,re.M)[1]
    forest_bytes=(repo/'runs/exp40_expected_utility/forest_ffull.npz').read_bytes()
    forest_encoded=base64.b64encode(forest_bytes).decode('ascii')
    correction_bytes=(repo/'runs/exp43_matrix_completion/correction_ffull.npz').read_bytes()
    correction_encoded=base64.b64encode(correction_bytes).decode('ascii')
    cells=[]
    def cell(kind,src,tag=None):
        idx=len(cells)
        data=dict(cell_type=kind,id=f'exp32-{idx:02d}',metadata={'tags':[tag]} if tag else {},source=src.strip().splitlines(True))
        if kind=='code':
            data.update(execution_count=None,outputs=[])
        cells.append(data)
    def code(title,*funcs):
        cell('markdown','## '+title)
        cell('code','\n\n'.join(inspect.getsource(f) for f in funcs),'model')
    cell('markdown',"""# SiClink reconstruction with trial-latency correction

This CPU notebook adjusts for trial-to-trial differences in visual response timing. It uses a shared model across both mice. Task 1 learns how strongly each neuron responds to different regions of a glyph, then combines a gain-profiled count likelihood with covariance-aware evidence. Task 2 estimates which labeled sessions best match the new day. Tasks 2 and 3 learn three temporal filters per neuron from response patterns that repeat across trials or days. A small image-pair regression model estimates the OCF between possible glyphs for all three tasks. Task 3 also uses a rank-eight correction fitted to residual contour scores between known training glyphs. A balanced posterior over the glyphs then selects the image with the highest expected score.

The 340 Task 1 candidate images, their 51.125-pixel rendering and the six response windows come from the [39.449 baseline notebook](https://www.kaggle.com/code/moranzavdi/siclink-gain-invariant-likelihood-lb-39-449). The source font is Noto Sans CJK SC Regular, licensed under SIL Open Font License 1.1. Run on the official competition dataset. The final cell writes both submission formats locally.""")
    cell('code',"""from __future__ import annotations
import base64
import csv
import io
import json
import zipfile
import zlib
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
from scipy.linalg import eigh, solve
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import softmax

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False
RELIABILITY_POWER = 0.75
WINDOWS = """+repr(WINDOWS),'model')
    code('Spike windows and glyph features',load_block,glyph_features,rich_features,sqdist,make_kernel,krr,krr_half,reliability,gain_ll,assign)
    code('Trial timing and noise covariance',align,signed_templates,GaussianEncoder,add_evidence,
         cross_repeat_covariance,source_weights,evidence)
    code('Reliable temporal responses',time_bank,time_components,project,score_time)
    code('Local receptive fields for unseen characters',edge_maps,project_simplex,Mixing,operator,spatial_operators,stacked,SpatialEvidence)
    code('Image choice under uncertainty',posterior,patch_similarity,RadicalAtlas,jaccard,pair_features,forest_prediction,pair_utility_matrix,corrected_utility)
    cell('markdown','## Image-pair model\n\nThis numerical tree ensemble was fitted only on pairs of official training glyphs and their official OCF scores. The archive contains plain arrays. The standalone model needs no external checkpoints.')
    cell('code','FOREST_DATA = '+repr(forest_encoded)+'''
with np.load(io.BytesIO(base64.b64decode(FOREST_DATA)), allow_pickle=False) as arrays:
    forest = {name:arrays[name] for name in arrays.files}''','forest')
    cell('code','CORRECTION_DATA = '+repr(correction_encoded)+'''
with np.load(io.BytesIO(base64.b64decode(CORRECTION_DATA)), allow_pickle=False) as arrays:
    correction = {name:arrays[name] for name in arrays.files}''','correction')
    code('Fit and decode each mouse',prepare_stimuli,latency_features,refine_unseen,predict_recordings,read_recording,predict_catalog)
    cell('markdown','## Candidate images and official recordings')
    cell('code','CAND_BITS = '+repr(encoded)+"""
candidates = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(CAND_BITS)), dtype=np.uint8)).reshape(340,64,64)*255
local_root = Path('data/official_dataset')
if (local_root/'catalog.json').is_file():
    root = local_root
else:
    catalogs = [p for p in Path('/kaggle/input').rglob('catalog.json') if (p.parent/'train/pictures.npz').exists()]
    roots = [p.parent for p in catalogs if np.load(p.parent/'train/pictures.npz')['images'].shape == (2748,64,64)]
    if len(roots) != 1:
        raise ValueError(f'Expected one official dataset root, found {roots}')
    root = roots[0]
print(root, candidates.shape)""")
    cell('code','predictions = predict_catalog(root, candidates, forest, correction)\nprint(len(predictions), "images decoded")')
    cell('markdown','## Export the local submission archives\n\nThe PNG archive contains one 64×64 grayscale image per sample ID. The official adapter converts it to the Kaggle CSV archive. The output directory is new on every run.')
    adapter=(repo/'sources/kaggle_submission_adapter/convert_to_kaggle.py').read_text()
    body=adapter[adapter.index('COUNTS ='):adapter.index("if __name__ ==")].strip()
    cell('code',body,'adapter')
    cell('code',"""from tempfile import mkdtemp
out_root = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('submissions')
out_root.mkdir(parents=True, exist_ok=True)
out = Path(mkdtemp(prefix='exp32_', dir=out_root))
png_zip = out/'submission.zip'
with zipfile.ZipFile(png_zip, 'x') as archive:
    for task, count in COUNTS.items():
        for i in range(count):
            sid = f'test_{task}_pic{i}'
            pixels = predictions[sid]
            assert pixels.shape == (64,64) and pixels.dtype == np.uint8
            data = io.BytesIO()
            Image.fromarray(pixels).save(data, format='PNG')
            archive.writestr(f'{task}/{sid}.png', data.getvalue())
kaggle_zip = out/'kaggle_submission.zip'
assert convert(png_zip, kaggle_zip) == len(predictions) == 30200
print(kaggle_zip)""")
    nb=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
            'language_info':{'name':'python'},'exp32':{'candidate_data_sha256':hashlib.sha256(encoded.encode()).hexdigest(),
            'adapter_source_sha256':hashlib.sha256(adapter.encode()).hexdigest(),'forest_sha256':hashlib.sha256(forest_bytes).hexdigest(),'correction_sha256':hashlib.sha256(correction_bytes).hexdigest()}},nbformat=4,nbformat_minor=5)
    path=repo/'notebooks/exp32_latency_reconstruction.ipynb'
    path.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
    for c in cells:
        if c['cell_type']=='code':
            compile(''.join(c['source']),str(path),'exec')
    return path


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('attachment',type=Path)
    print(build(p.parse_args().attachment))
