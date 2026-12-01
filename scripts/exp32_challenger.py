"""Evaluate a prespecified combination separately from the discovery tournament."""
import json
import numpy as np
from scripts.supervise_exp32 import HOME_RUN,RUNS,evaluate,wait_path
from scripts.exp32_cluster_report import fold_gains


def main():
    arm='latency_combo'
    root='exp32_challenger'
    tasks=['t1','t2','t3']
    if not evaluate([0,1],tasks,[arm],root,'challenger_discovery'):
        return
    # Both folds must improve every task-mean before using reserve compute.
    for t in tasks:
        for f in [0,1]:
            rec=json.loads((RUNS/root/f'{t}_{arm}_f{f}.json').read_text())
            if np.mean([r['delta_mean'] for r in rec])<=0:
                (HOME_RUN/'challenger_rejected').touch()
                return
    if not wait_path(HOME_RUN/'frozen_scores.json'):
        return
    if not evaluate([2,3],tasks,[arm],root,'challenger_confirm'):
        return
    plan={f'{task}/mice{mi}':dict(arm=arm,root=root) for task in tasks for mi in (1,2)}
    rows={}
    for f in range(4):
        results=[]
        for t in tasks:
            rec=json.loads((RUNS/root/f'{t}_{arm}_f{f}.json').read_text())
            results.append(dict(task=t,ocf=float(np.mean([r['ocf'] for r in rec])),delta=float(np.mean([r['delta_mean'] for r in rec]))))
        rows[f]=dict(tasks=results,paired=fold_gains(plan,f,reserve_root=root))
    (HOME_RUN/'challenger_results.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
