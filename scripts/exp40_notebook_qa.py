import base64
import hashlib
import json
import numpy as np
from scripts.supervise_exp32 import ROOT,RUNS,HOME_RUN,launch,wait_path
from siclink.paths import load_paths


def main():
    path=ROOT/'notebooks/exp32_latency_reconstruction.ipynb'
    nb=json.loads(path.read_text())
    env={}
    for cell in nb['cells']:
        if set(cell.get('metadata',{}).get('tags',[]))&{'model','forest'}:
            exec(compile(''.join(cell['source']),str(path),'exec'),env)
    assert hashlib.sha256(base64.b64decode(env['FOREST_DATA'])).hexdigest()==nb['metadata']['exp32']['forest_sha256']
    pics=np.load(load_paths().official/'train/pictures.npz')['images']
    matrix=env['pair_utility_matrix'](((pics>=128)*255).astype('B'),env['forest'])
    ref=np.load(RUNS/'exp40_expected_utility'/'utility_ffull.npy',mmap_mode='r')
    worst=float(np.abs(matrix-ref).max())
    assert worst<1e-4,worst
    (HOME_RUN/'full_forest_parity.json').write_text(json.dumps(dict(shape=list(ref.shape),max_abs=worst),indent=2))
    for f in (2,3,0,1):
        if not wait_path(RUNS/'exp40_fixed_t3'/f't3_fixed36_f{f}.json') or not wait_path(RUNS/'exp40_expected_utility'/f'forest_f{f}.npz'):
            return
        if not launch(['scripts/verify_exp32_promoted.py','--fold',str(f),'--notebook',str(path),'--utility'],HOME_RUN/f'final_parity_f{f}.log'):
            return
    (HOME_RUN/'final_parity_done').touch()


if __name__=='__main__':
    main()
