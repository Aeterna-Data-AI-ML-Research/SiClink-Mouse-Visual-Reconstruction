"""Independently score the reference method for every prediction on reserve fold 2."""
import json
import multiprocessing as mp
import sys
import numpy as np
from scripts.exp50_independent_ocf import batch,init
from scripts.supervise_exp32 import HOME_RUN,RUNS,launch,wait_path

def run():
    candidate=[]
    for f in (2,3):
        for t in ('t1','t2','t3'):
            with np.load(RUNS/'exp32_release'/f'{t}_release_f{f}.npz') as z:
                for m in range(2):
                    candidate.append(z[f'pred{m}'].astype('int64')*2748+z[f'truth{m}'])
    candidate=np.unique(np.concatenate(candidate))
    refs={}
    for t in ('t1','t2','t3'):
        with np.load(RUNS/('exp32_overnight' if t=='t1' else 'exp32_closed')/f'{t}_base_f2.npz') as z:
            for m in range(2):
                truth=z[f'truth{m}']
                refs[t,m]=z[f'pred{m}'].astype('int64')*2748+truth,truth,z[f'scores{m}']
    required=np.unique(np.concatenate([k for k,y,v in refs.values()]))
    missing=np.setdiff1d(required,candidate)
    out=HOME_RUN/'reference_ocf';out.mkdir(exist_ok=True)
    extra=np.zeros(len(missing),dtype='f')
    size=64
    jobs=[]
    for i in range(0,len(missing),size):
        path=out/f'{i}.npy'
        if path.exists():extra[i:i+size]=np.load(path)
        else:jobs.append((i,missing[i:i+size]))
    with mp.get_context('spawn').Pool(5,initializer=init) as pool:
        for n,(i,v) in enumerate(pool.imap_unordered(batch,jobs),1):
            extra[i:i+len(v)]=v
            np.save(out/f'{i}.npy',v)
            if n%40==0:print(n,'/',len(jobs),flush=True)
    completed=HOME_RUN/'independent_ocf.json'
    if not completed.exists() and not wait_path(completed):return
    import hashlib
    sha=hashlib.sha256(candidate.tobytes()).hexdigest()[:12]
    vals=np.concatenate([np.load(HOME_RUN/'independent_ocf'/f'{sha}_{i}.npy') for i in range(0,len(candidate),128)])
    allkeys=np.r_[candidate,missing];allvals=np.r_[vals,extra];order=np.argsort(allkeys)
    result={}
    for (t,m),(keys,truth,v) in refs.items():
        actual=allvals[order[np.searchsorted(allkeys[order],keys)]]
        if len(truth)!=len(v):
            o=np.argsort(truth.reshape(-1,340),axis=1)
            actual=np.take_along_axis(actual.reshape(o.shape),o,axis=1).mean(0)
        err=float(np.max(np.abs(actual-v)))
        assert err<1e-4,(t,m,err)
        result[f'{t}/mice{m+1}']=dict(n=len(keys),max_abs=err)
    (HOME_RUN/'independent_reference_f2.json').write_text(json.dumps(dict(unique_directed_pairs=len(required),new_pairs=len(missing),tasks=result),indent=2))
if __name__=='__main__':
    if len(sys.argv)>1:run()
    else:launch(['scripts/exp50_reference_ocf_check.py','run'],HOME_RUN/'independent_reference.log')
