"""Recalculate both confirmation folds with the official scorer and an empty cache."""
import hashlib
import json
import multiprocessing as mp
import os
import sys
import numpy as np
from scripts.supervise_exp32 import RUNS,HOME_RUN,launch
from siclink.metrics import eval_ocf_uint8
from siclink.paths import load_paths


def init():
    global PIX
    PIX=((np.load(load_paths().official/'train/pictures.npz')['images']>=128)*255).astype('B')
def batch(args):
    start,keys=args
    ai,bi=np.divmod(keys,2748)
    return start,eval_ocf_uint8(PIX[ai],PIX[bi],device='cpu',batch_size=8)
def run():
    paths=[RUNS/'exp32_release'/f't{t}_release_f{f}.npz' for f in (2,3) for t in (1,2,3)]
    byfile={}
    for path in paths:
        byfile[path]=[]
        with np.load(path) as z:
            for m in range(2):
                truth=z[f'truth{m}'];pred=z[f'pred{m}'];score=z[f'scores{m}']
                byfile[path].append((pred.astype('int64')*2748+truth,score,truth))
    keys=np.unique(np.concatenate([x for items in byfile.values() for x,y,z in items]))
    out=HOME_RUN/'independent_ocf'
    out.mkdir(exist_ok=True)
    digest=hashlib.sha256(keys.tobytes()).hexdigest()[:12]
    size=128
    jobs=[(i,keys[i:i+size]) for i in range(0,len(keys),size) if not (out/f'{digest}_{i}.npy').exists()]
    with mp.get_context('spawn').Pool(min(10,os.cpu_count() or 6),initializer=init) as pool:
        for counter,(i,v) in enumerate(pool.imap_unordered(batch,jobs),1):
            np.save(out/f'{digest}_{i}.npy',v)
            if counter%24==0:print(counter,'/',len(jobs),flush=True)
    vals=np.concatenate([np.load(out/f'{digest}_{i}.npy') for i in range(0,len(keys),size)])
    results={}
    for path,items in byfile.items():
        rows=[]
        for k,expected,truth in items:
            score=vals[np.searchsorted(keys,k)]
            if len(expected)!=len(score):
                order=np.argsort(truth.reshape(-1,340),axis=1)
                score=np.take_along_axis(score.reshape(order.shape),order,axis=1).mean(0)
            assert score.shape==expected.shape
            difference=float(np.max(np.abs(score-expected)))
            rows.append(dict(predictions=len(k),max_abs=difference,ocf=float(score.mean(dtype='d'))))
            assert difference<1e-4,(path,difference)
        results[path.stem]=rows
    report=dict(unique_directed_pairs=len(keys),validation_images=sum(len(k) for items in byfile.values() for k,_,_ in items),
                folds=results)
    (HOME_RUN/'independent_ocf.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    if len(sys.argv)>1:run()
    else:launch(['scripts/exp50_independent_ocf.py','run'],HOME_RUN/'independent_ocf.log')
