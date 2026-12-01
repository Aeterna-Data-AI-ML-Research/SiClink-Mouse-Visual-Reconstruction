import json
from scripts.supervise_exp32 import RUNS,launch,wait_path


def main():
    out=RUNS/'exp43_matrix_completion'
    for f in (0,1):
        if not wait_path(RUNS/'exp40_fixed_t3'/f't3_fixed36_f{f}.json'):
            return
        if not launch(['scripts/exp43_matrix_completion.py','--fold',str(f),'--tasks','t2','t3','--arms','bias','factor'],out/f'f{f}.log'):
            return
    for t in ('t2','t3'):
        eligible=[]
        for arm in ('bias','factor'):
            rows=[json.loads((out/f'{t}_{arm}_f{i}.json').read_text()) for i in (0,1)]
            if min(r['delta_mean'] for r in rows)>=.25 and min(r['z'] for r in rows)>=1.5:
                eligible.append((sum(r['delta_mean'] for r in rows),arm))
        if eligible:
            best=max(eligible)[1]
            for f in (2,3):
                if not wait_path(RUNS/'exp40_fixed_t3'/f't3_fixed36_f{f}.json'):
                    return
                if not launch(['scripts/exp43_matrix_completion.py','--fold',str(f),'--tasks',t,'--arms',best],out/f'{t}_f{f}.log'):
                    return
    (out/'finished').touch()


if __name__=='__main__':
    main()
