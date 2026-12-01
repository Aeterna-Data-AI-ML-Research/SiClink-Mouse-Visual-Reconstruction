"""Apply the repository's two-fold gate, run the frozen notebook and audit its local archives."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
from scripts.supervise_exp32 import ROOT,RUNS,HOME_RUN,launch,wait_path
from siclink.paths import ALLOW_KAGGLE_SUBMIT,load_paths


def gate():
    assert ALLOW_KAGGLE_SUBMIT is False
    champion=json.loads((RUNS/'autoresearch/CHAMPION.json').read_text())
    scores=json.loads((HOME_RUN/'release_scores.json').read_text())
    record=[]
    for f in (0,1):
        floor=champion['floors'][f'fold{f}']
        # Champion metadata retain both the immutable recovered package's floor
        # and older slot comparisons. Take the higher documented reference on
        # every task, including the higher mouse if slot records differ.
        larger=[]
        for task in ('S1','S2','S3'):
            refs=[floor[task]]
            for m in (1,2):
                slot=champion['slots'][f'{task}/mice{m}']
                refs.append(slot[f'fold{f}'] or slot['ocf_2fold'])
            larger.append(max(refs))
        entry=scores[str(f)]
        candidate=entry['candidate']
        assert all(a>=b for a,b in zip(candidate,larger))
        gain=float(np.mean(candidate)-max(np.mean(larger),champion['equal_mean_2fold']))
        # For any paired 0-100 scores, the SD of their difference is <=100.
        # Average within each glyph first. Allow maximal dependence between
        # the tasks and between the two mice (triangle inequality for SE).
        # This bound needs neither reconstructed champion per-row outputs
        # nor an assumption that its three task estimates were independent.
        se_upper=(100/np.sqrt(339)+200/np.sqrt(2407))/3
        z_lower=gain/se_upper
        assert gain>=.30 and z_lower>=2.5 and entry['paired']['z']>=2.5
        record.append(dict(fold=f,documented_reference_upper=larger,ocf=candidate,
                    gain_lower=gain,cluster_se_upper=se_upper,z_lower=z_lower,
                    paired_z_vs_39449=entry['paired']['z']))
    (HOME_RUN/'full_refit_gate.json').write_text(json.dumps(dict(champion=champion['package'],folds=record,
        units='glyph clusters within fixed folds',permission_to_upload=False),indent=2))
    return record

def package():
    gate()
    path=ROOT/'notebooks/exp32_latency_reconstruction.ipynb'
    notebook=path.read_bytes()
    sha=hashlib.sha256(notebook).hexdigest()
    smoke=json.loads((HOME_RUN/'release_adapter_check.json').read_text())
    assert smoke['notebook_sha256']==sha
    for f in range(4):
        data=json.loads((HOME_RUN/f'spectral_notebook_parity_f{f}.json').read_text())
        assert sum(v['rows'] for v in data.values())==21304 and not any(v['different'] for v in data.values())
    env={}
    for cell in json.loads(notebook)['cells']:
        if cell['cell_type']=='code':
            exec(compile(''.join(cell['source']),str(path),'exec'),env)
    assert env['ALLOW_KAGGLE_SUBMIT'] is False
    out=env['kaggle_zip'];png=env['png_zip'];predictions=env['predictions']
    assert out.parent.parent.resolve()==(ROOT/'submissions').resolve()
    catalog=json.loads((load_paths().official/'catalog.json').read_text())['blocks']
    expected=set()
    for b in catalog:
        if b['split']=='test':
            with np.load(load_paths().official/b['path']) as z:
                expected.update(z['sample_ids'].astype(str))
    assert set(predictions)==expected and len(expected)==30200
    pixels={}
    stats={}
    with zipfile.ZipFile(out) as packed,zipfile.ZipFile(png) as raw:
        assert packed.namelist()==['submission.csv']
        assert len(raw.namelist())==30200
        rows=csv.DictReader(io.TextIOWrapper(packed.open('submission.csv')))
        assert rows.fieldnames==['sample_id','prediction']
        seen=set()
        for row in rows:
            sid=row['sample_id']; t=sid.split('_')[1]
            assert sid in expected and sid not in seen
            seen.add(sid)
            with Image.open(io.BytesIO(base64.b64decode(row['prediction'],validate=True))) as im:
                assert im.mode=='L' and im.size==(64,64) and im.format=='PNG'
                image=np.array(im)
            with Image.open(io.BytesIO(raw.read(f'{t}/{sid}.png'))) as im:
                assert im.mode=='L' and np.array_equal(np.array(im),image)
            assert np.array_equal(predictions[sid],image) and image.max()==255 and image.min()==0
            vals=stats.setdefault(t,dict(rows=0,ink=0.))
            vals['rows']+=1;vals['ink']+=float(image.mean()/255)
            pixels.setdefault(t,set()).add(image.tobytes())
        assert seen==expected
    for t,s in stats.items():
        s['mean_ink']=s.pop('ink')/s['rows'];s['different_images']=len(pixels[t])
        assert s['rows']==env['COUNTS'][t]
    report=dict(archive=str(out.resolve()),png_archive=str(png.resolve()),notebook_sha256=sha,
                archive_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),verified_rows=30200,tasks=stats,uploaded=False)
    (HOME_RUN/'local_package.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    import sys
    if len(sys.argv)>1:package()
    elif wait_path(HOME_RUN/'spectral_parity_done'):
        launch(['scripts/exp50_package.py','package'],HOME_RUN/'local_package.log')
