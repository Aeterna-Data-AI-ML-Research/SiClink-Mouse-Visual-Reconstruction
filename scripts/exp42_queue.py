import json
from itertools import permutations
import numpy as np
from scipy.special import softmax
from scripts.exp42_permutation import marginals
from scripts.supervise_exp32 import RUNS,launch,wait_path
from siclink.paths import load_paths


def main():
    out=RUNS/'exp42_permutation'
    images=np.load(load_paths().demo/'train/pictures.npz')['images'].reshape(8,-1).astype('f')
    logits=images@images.T
    logits+=(np.random.default_rng(42).normal(size=(8,8))*.2*logits.std()).astype('f')
    temp=.65
    a,p,tv=marginals(logits,temp,burn=1200,samples=2500)
    centered=logits-logits.mean(1,keepdims=True)
    centered-=centered.mean(0)
    centered/=np.median(centered.std(1))*temp
    perms=np.array(list(permutations(range(8))))
    prob=softmax(centered[np.arange(8),perms].sum(1))
    exact=np.stack([np.bincount(perms[:,i],weights=prob,minlength=8) for i in range(8)])
    error=float(np.abs(a-exact).sum(1).mean()/2)
    assert error<.07,error
    (out/'smoke.json').write_text(json.dumps(dict(gibbs_tv=error,sinkhorn_tv=float(np.abs(p-exact).sum(1).mean()/2),chain_tv=tv),indent=2))
    tasks=['t2','t3']
    for f in range(4):
        if f==2:
            tasks=[t for t in tasks if all(json.loads((out/f'{t}_f{i}.json').read_text())['versus_sharp']['delta_mean']>=.25 and
                                            json.loads((out/f'{t}_f{i}.json').read_text())['delta_mean']>.3 for i in (0,1))]
            (out/'qualified.json').write_text(json.dumps(tasks))
            if not tasks:
                break
        if f<2 and not wait_path(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy'):
            return
        if not launch(['scripts/exp42_evaluate.py','--fold',str(f),'--tasks',*tasks],out/f'f{f}.log'):
            return
    (out/'finished').touch()


if __name__=='__main__':
    main()
