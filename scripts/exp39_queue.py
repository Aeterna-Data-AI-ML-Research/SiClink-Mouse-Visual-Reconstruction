import json
import numpy as np
from scripts.exp39_spatial_gaussian import operator,stacked
from scripts.supervise_exp32 import RUNS,launch
from scripts.run_exp29_gain39_timing import load_train
from siclink.paths import load_paths


def main():
    demo=next(iter(load_train(load_paths().demo).values()))['X']
    op=operator(np.eye(len(demo)),np.eye(len(demo)))
    assert np.isfinite(stacked([op,op],demo)[0]).all()
    out=RUNS/'exp39_spatial_gaussian'
    tasks=['t1','t2','t3']
    for f in range(6):
        if f==2:
            thresholds={'t1':.5,'t2':.5,'t3':.2}
            tasks=[t for t in tasks if all(json.loads((out/f'{t}_f{i}.json').read_text())['delta_mean']>=thresholds[t] for i in (0,1))]
            (out/'qualified.json').write_text(json.dumps(tasks))
        if f==4:
            tasks=[t for t in tasks if t=='t1' and all(json.loads((out/f'{t}_f{i}.json').read_text())['delta_mean']>0 for i in (2,3))]
        if not tasks:
            break
        if not launch(['scripts/exp39_spatial_gaussian.py','--fold',str(f),'--tasks',*tasks],out/f'f{f}.log'):
            return
    (out/'finished').touch()


if __name__=='__main__':
    main()
