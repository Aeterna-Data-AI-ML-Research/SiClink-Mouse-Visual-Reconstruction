"""Finish still-missing reference batches from the opposite end of the bounded queue."""
import multiprocessing as mp
import sys
import numpy as np
from scripts.exp50_independent_ocf import init,batch
from scripts.exp50_reference_ocf_check import run
from scripts.supervise_exp32 import HOME_RUN,RUNS,launch

def main():
    a=set();b=set()
    for f in (2,3):
        for t in ('t1','t2','t3'):
            with np.load(RUNS/'exp32_release'/f'{t}_release_f{f}.npz') as z:
                for m in range(2):
                    a.update((z[f'pred{m}'].astype('int64')*2748+z[f'truth{m}']).tolist())
            if f==2:
                with np.load(RUNS/('exp32_overnight' if t=='t1' else 'exp32_closed')/f'{t}_base_f2.npz') as z:
                    for m in range(2):
                        b.update((z[f'pred{m}'].astype('int64')*2748+z[f'truth{m}']).tolist())
    misses=np.array(sorted(b-a))
    out=HOME_RUN/'reference_ocf'
    with mp.get_context('spawn').Pool(5,initializer=init) as pool:
        for high in range(((len(misses)-1)//64)*64,-1,-512):
            work=[(i,misses[i:i+64]) for i in range(high,max(-1,high-512),-64) if not (out/f'{i}.npy').exists()]
            if not work:continue
            for i,v in pool.imap_unordered(batch,work):
                path=out/f'{i}.npy'
                if not path.exists():
                    temp=out/f'{i}.tail.npy'
                    np.save(temp,v);temp.replace(path)
    run()
if __name__=='__main__':
    if len(sys.argv)>1:main()
    else:launch(['scripts/exp50_reference_tail.py','run'],HOME_RUN/'reference_tail.log')
