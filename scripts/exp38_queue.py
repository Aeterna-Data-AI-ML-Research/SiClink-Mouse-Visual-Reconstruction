import json
from scripts.supervise_exp32 import RUNS, launch


def main():
    out=RUNS/'exp38_posterior_renderer'
    tasks=['t2','t3']
    for f in range(4):
        if f==1:
            tasks=[t for t in tasks if json.loads((out/'f0'/f'{t}.json').read_text())['delta_mean']>-.5]
        if f==2:
            tasks=[t for t in tasks if all(json.loads((out/f'f{i}'/f'{t}.json').read_text())['delta_mean']>=.3 for i in (0,1))]
        if not tasks:
            break
        if not launch(['scripts/exp38_posterior_renderer.py','--fold',str(f),'--tasks',*tasks],out/f'fold{f}.log'):
            return
    (out/'finished').touch()


if __name__=='__main__':
    main()
