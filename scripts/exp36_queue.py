import json
import numpy as np
from scripts.supervise_exp32 import RUNS,launch
from scripts.exp36_multiset import shared_space
from scripts.run_exp29_gain39_timing import load_train
from siclink.paths import load_paths


def main():
    x=next(iter(load_train(load_paths().demo).values()))['X'].astype('d')
    n=len(x)
    k=dict(K_tt=np.eye(n),K_ct=np.eye(n),K_inv=np.eye(n)*.5)
    d,p=shared_space([x,x+1,x*.5],[x,x+1,x*.5],k)
    assert all(np.isfinite(v).all() for v in d) and all(np.isfinite(v).all() for v in p.values())
    out=RUNS/'exp36_multiset'
    for fold in range(4):
        if fold==2:
            scores=[json.loads((out/f'f{i}.json').read_text()) for i in (0,1)]
            if min(y['delta_mean'] for y in scores)<1 or min(y['z'] for y in scores)<1.5:
                break
        if not launch(['scripts/exp36_multiset.py','--fold',str(fold)],out/f'f{fold}.log'):
            return
    (out/'finished').touch()


if __name__=='__main__':
    main()
