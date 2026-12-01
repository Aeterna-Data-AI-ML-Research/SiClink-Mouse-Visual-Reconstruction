import sys
from scripts.supervise_exp32 import RUNS,launch

if __name__=='__main__':
    task=sys.argv[1]
    out=RUNS/f'exp50_fullbank_{task}'
    out.mkdir(exist_ok=True)
    for i in (2,3,0,1):
        cmd=['scripts/exp40_transfer.py','--task',task,'--position',str(i),'--temperature','.20' if task=='t2' else '.36','--spectral']
        if task=='t3': cmd.append('--factor')
        if not launch(cmd,out/f'{task}_{i}.log'):break
    else:(out/'finished').touch()
