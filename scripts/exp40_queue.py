import json
import numpy as np
from scripts.exp40_expected_utility import pair_features
from scripts.supervise_exp32 import RUNS,launch
from siclink.paths import load_paths


def main():
    pix=np.load(load_paths().demo/'train/pictures.npz')['images']
    assert all(f.shape==(len(pix),len(pix)) and np.isfinite(f).all() for f in pair_features(pix))
    out=RUNS/'exp40_expected_utility'
    arms=['sharp','calibrated']
    for f in (0,1):
        if not launch(['scripts/exp40_expected_utility.py','--fold',str(f),'--tasks','t2','t3','--arms',*arms],out/f'f{f}.log'):
            return
    for task in ('t2','t3'):
        eligible=[]
        for arm in arms:
            r=[json.loads((out/f'{task}_{arm}_f{f}.json').read_text()) for f in (0,1)]
            if min(x['delta_mean'] for x in r)>=.30 and min(x['z'] for x in r)>=1.5:
                eligible.append((sum(x['delta_mean'] for x in r),arm))
        if eligible:
            _,best=max(eligible)
            for f in (2,3):
                if not launch(['scripts/exp40_expected_utility.py','--fold',str(f),'--tasks',task,'--arms',best],out/f'{task}_f{f}.log'):
                    return
    (out/'finished').touch()


if __name__=='__main__':
    main()
