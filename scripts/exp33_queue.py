import json
import numpy as np
from scripts.supervise_exp32 import HOME_RUN,RUNS,launch
from scripts.exp33_conditional_timing import rate_and_timing
from scripts.run_exp29_gain39_timing import load_train
from siclink.paths import load_paths
from siclink.exp28_krr_assign.baseline import load_block


def main(method="timing"):
    root=load_paths().demo
    e=next(e for e in json.loads((root/'catalog.json').read_text())['blocks'] if e['split']=='train')
    x=load_block(root/e['path'],e['n_units'],windows=[(i,i+1) for i in range(25)])['X'].reshape(-1,1,e['n_units'],25)
    assert np.isfinite(rate_and_timing(x,x.mean((0,1)))[1]).all()
    if method=='learned':
        import torch
        from scripts.exp35_residual_metric import ResidualMetric
        raw=torch.tensor(x[:,0,:,0],device='mps')
        model=ResidualMetric(raw.shape[1]).to('mps')
        model.embed(raw,model.query).sum().backward()
    if method=='states':
        from scripts.exp34_gain_states import GainStates
        tiny=GainStates.__new__(GainStates)
        tiny.b=np.zeros((4,6))
        tiny.prior=np.ones(4)/4
        count=np.repeat(x[:,:,0,:6],2,axis=1)
        assert np.allclose(tiny.correction(count,np.ones((3,6)),np.ones(6)),0.)
    out=RUNS/{'timing':'exp33_conditional_timing','states':'exp34_gain_states','learned':'exp35_residual_metric'}[method]
    out.mkdir(exist_ok=True)
    for f in (0,1):
        if not launch(['scripts/exp33_conditional_timing.py','--method',method,'--fold',str(f),'--tasks','t2','t3'],out/f'f{f}.log'):
            return
    qualified=[]
    for task in ('t2','t3'):
        results=[json.loads((out/f'{task}_f{f}.json').read_text()) for f in (0,1)]
        if min(v['delta_mean'] for v in results)>=.5 and min(v['z'] for v in results)>=1.5:
            qualified.append(task)
    (out/'qualified.json').write_text(json.dumps(qualified))
    if qualified:
        for f in (2,3):
            if not launch(['scripts/exp33_conditional_timing.py','--method',method,'--fold',str(f),'--tasks',*qualified],out/f'f{f}.log'):
                return
    (out/'finished').touch()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--method",choices=["timing","states","learned"],default="timing")
    main(p.parse_args().method)
