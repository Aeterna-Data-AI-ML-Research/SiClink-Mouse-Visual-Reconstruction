"""Export confirmed choices and compare every benchmark pixel with the standalone notebook."""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile
import numpy as np
from PIL import Image
from scripts.build_exp32_notebook import build
from scripts.supervise_exp32 import ROOT,RUNS,HOME_RUN,launch,wait_path

def smoke(path):
    nb=json.loads(path.read_text())
    env={}
    for c in nb['cells']:
        if c.get('cell_type')=='code':
            code=''.join(c['source'])
            compile(code,str(path),'exec')
            if set(c['metadata'].get('tags',[]))&{'model','correction','forest','adapter'}:
                exec(code,env)
    meta=nb['metadata']['exp32']
    assert hashlib.sha256(base64.b64decode(env['CORRECTION_DATA'])).hexdigest()==meta['correction_sha256']
    assert hashlib.sha256(base64.b64decode(env['FOREST_DATA'])).hexdigest()==meta['forest_sha256']
    adapter=(ROOT/'sources/kaggle_submission_adapter/convert_to_kaggle.py').read_text()
    src=next(''.join(c['source']) for c in nb['cells'] if 'adapter' in c['metadata'].get('tags',[]))
    assert src==adapter[adapter.index('COUNTS ='):adapter.index('if __name__ ==')].strip()
    assert env['ALLOW_KAGGLE_SUBMIT'] is False and sum(env['COUNTS'].values())==30200
    # Small round trip exercises the converter itself without creating competition predictions.
    with TemporaryDirectory() as temp:
        inp=Path(temp)/'images.zip';out=Path(temp)/'csv.zip'
        expected={}
        demo=np.load(ROOT/'data/demo_dataset/train/pictures.npz')['images']
        with zipfile.ZipFile(inp,'w') as archive:
            for j,t in enumerate(env['COUNTS']):
                sid=f'test_{t}_pic0';img=((demo[j]>=128)*255).astype('B')
                expected[sid]=img
                buf=io.BytesIO();Image.fromarray(img).save(buf,format='PNG')
                archive.writestr(f'{t}/{sid}.png',buf.getvalue())
        env['COUNTS']={t:1 for t in env['COUNTS']}
        assert env['convert'](inp,out)==3
        with zipfile.ZipFile(out) as z:
            records=list(csv.DictReader(io.TextIOWrapper(z.open('submission.csv'))))
            assert set(expected)=={r['sample_id'] for r in records}
            for r in records:
                with Image.open(io.BytesIO(base64.b64decode(r['prediction']))) as img:
                    assert img.size==(64,64) and img.mode=='L'
                    np.testing.assert_array_equal(np.array(img),expected[r['sample_id']])
    (HOME_RUN/'release_adapter_check.json').write_text(json.dumps(dict(demo_roundtrip_rows=3,adapter_exact_source=True,
                    notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2))

def main(attachment):
    for f in range(6):
        p=RUNS/'exp44_unseen_utility'/f't0.22_f{f}.json'
        if not wait_path(p): return
        assert json.loads(p.read_text())['delta_mean']>0
    path=build(attachment)
    smoke(path)
    for f in (2,3,0,1):
        if not launch(['scripts/verify_exp32_promoted.py','--fold',str(f),'--notebook',str(path),'--utility','--latest'],HOME_RUN/f'spectral_parity_f{f}.log'):
            return
    (HOME_RUN/'spectral_parity_done').touch()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('attachment',type=Path)
    main(parser.parse_args().attachment)
