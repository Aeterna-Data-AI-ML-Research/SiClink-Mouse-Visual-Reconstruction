"""Score the previously validated Task 3 correction alongside the frozen policy."""
import json
import numpy as np
from scripts.supervise_exp32 import HOME_RUN,RUNS,evaluate,wait_path


def main():
    if not wait_path(HOME_RUN/'frozen_scores.json'):
        return
    plan=json.loads((HOME_RUN/'frozen_plan.json').read_text())
    if plan['t3/mice1']['arm']=='rank8':
        directory=RUNS/'exp32_confirm'
    else:
        if not evaluate([2,3],['t3'],['rank8'],'exp32_rank8','control_t3_rank8'):
            return
        directory=RUNS/'exp32_rank8'
    rows=[]
    for fold in (2,3):
        with np.load(directory/f't3_rank8_f{fold}.npz') as prior, np.load(RUNS/'exp32_closed'/f't3_base_f{fold}.npz') as baseline:
            deltas=[]
            for mi in (0,1):
                # Earlier work promoted the rank-eight correction on mouse 1 alone.
                control=(prior if mi==0 else baseline)[f'scores{mi}']
                selected=plan[f't3/mice{mi+1}']['arm']
                if selected=='base':
                    scores=baseline[f'scores{mi}']
                else:
                    with np.load(RUNS/'exp32_confirm'/f't3_{selected}_f{fold}.npz') as z:
                        scores=z[f'scores{mi}']
                deltas.append((scores-control).reshape(3,-1).mean(0))
            d=np.mean(deltas,axis=0)
            rng=np.random.default_rng(42+fold)
            b=[rng.choice(d,len(d)).mean() for _ in range(2000)]
            rows.append(dict(fold=fold,delta=float(d.mean()),ci95=np.quantile(b,[.025,.975]).tolist()))
    (HOME_RUN/'prior_comparison.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
