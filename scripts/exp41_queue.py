import json
import numpy as np
import torch
from scripts.exp41_decision_calibration import actions
from scripts.supervise_exp32 import RUNS,launch,wait_path
from siclink.paths import load_paths


def main():
    images=np.load(load_paths().demo/'train/pictures.npz')['images'].reshape(-1,4096).astype('f')
    s=images@images.T
    c,b=actions(s,torch.tensor(s,device='mps'))
    assert c.shape==(len(s),6) and b.max()<4
    out=RUNS/'exp41_decision_calibration'
    for f in (0,1):
        if all((out/f'{task}_adaptive_f{f}.json').exists() for task in ('t2','t3')):
            continue
        if not wait_path(RUNS/'exp40_expected_utility'/f't3_calibrated_f{f}.json'):
            return
        if not launch(['scripts/exp41_decision_calibration.py','--fold',str(f),'--tasks','t2','t3'],out/f'f{f}.log'):
            return
    chosen={}
    for task in ('t2','t3'):
        choices=[]
        for arm in ('global','adaptive'):
            result=[json.loads((out/f'{task}_{arm}_f{f}.json').read_text()) for f in (0,1)]
            if min(r['delta_mean'] for r in result)>=.3 and min(r['versus_sharp']['delta_mean'] for r in result)>=.2:
                choices.append((sum(r['versus_sharp']['delta_mean'] for r in result),arm))
        if choices:
            chosen[task]=max(choices)[1]
    (out/'qualified.json').write_text(json.dumps(chosen))
    if chosen:
        for f in (2,3):
            if not launch(['scripts/exp41_decision_calibration.py','--fold',str(f),'--tasks',*chosen],out/f'f{f}.log'):
                return
    (out/'finished').touch()


if __name__=='__main__':
    main()
