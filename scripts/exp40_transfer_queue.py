import json
from scripts.supervise_exp32 import RUNS,launch,wait_path


def main():
    out=RUNS/'exp40_fullbank'
    if not wait_path(RUNS/'exp40_expected_utility'/'utility_ffull.npy'):
        return
    for task,positions,temp in [('t2',(0,1,2,3),.20),('t3',(2,0,1),.36)]:
        if task=='t3':
            records=[RUNS/'exp41_decision_calibration'/f't3_global_f{i}.json' for i in (2,3)]
            if not all(wait_path(p) for p in records):
                return
            if any(json.loads(p.read_text())['delta_mean']<=0 for p in records):
                continue
        for i in positions:
            if not launch(['scripts/exp40_transfer.py','--task',task,'--position',str(i),'--temperature',str(temp)],out/f'{task}_{i}.log'):
                return
    (out/'finished').touch()


if __name__=='__main__':
    main()
