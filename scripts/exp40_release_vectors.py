"""Collect the exact score arrays behind the three-task notebook."""
import numpy as np
from scripts.supervise_exp32 import RUNS


def collect():
    out=RUNS/'exp32_release'
    out.mkdir(exist_ok=True)
    for f in range(4):
        for task in ('t1','t2','t3'):
            arrays={}
            for mi,mouse in enumerate(('mice1','mice2')):
                if task=='t1':
                    source=RUNS/'exp44_unseen_utility'/f't0.22_f{f}_{mouse}.npz'
                else:
                    root='exp50_reliable_time'
                    arm='0.75' if task=='t2' else '0.35'
                    source=RUNS/root/f'{task}_{arm}_f{f}_{mouse}.npz'
                suffix=''
                with np.load(source) as z:
                    for key in ['scores','pred','truth']:
                        arrays[key+str(mi)]=z[key+suffix]
            np.savez_compressed(out/f'{task}_release_f{f}.npz',**arrays)


if __name__=='__main__':
    collect()
