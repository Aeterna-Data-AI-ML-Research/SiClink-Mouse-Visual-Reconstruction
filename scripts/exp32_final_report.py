"""Write the fold-level overnight decision with conservative paired uncertainty."""
import json
import numpy as np
from scripts.supervise_exp32 import HOME_RUN,RUNS


def summarize():
    frozen=json.loads((HOME_RUN/'frozen_plan.json').read_text())
    results=json.loads((HOME_RUN/'frozen_scores.json').read_text())
    rows=['# Overnight local validation results','',
          'The policy was frozen on folds 0 and 1 before confirmation on folds 2 and 3.',
          '', '| Task and mouse | Selected candidate | Discovery Δ F0 / F1 | Reserve Δ F2 / F3 | Reserve z F2 / F3 |',
          '|---|---|---:|---:|---:|']
    for slot,info in frozen.items():
        task,mouse=slot.split('/')
        mi=int(mouse[-1])-1
        reserve=[]
        for fold in (2,3):
            delta,z=0.,0.
            if info['arm']!='base':
                d=json.loads((RUNS/'exp32_confirm'/f'{task}_{info["arm"]}_f{fold}.json').read_text())[mi]
                delta,z=d['delta_mean'],d['z']
            reserve.append((delta,z))
        rows.append(f'| {slot} | {info["arm"]} | '+ ' / '.join(f'{x:+.3f}' for x in info['fold_deltas'])+' | '+
                    ' / '.join(f'{x[0]:+.3f}' for x in reserve)+' | '+' / '.join(f'{x[1]:.2f}' for x in reserve)+' |')
    rows+=['','| Fold | Baseline T1 / T2 / T3 | Candidate T1 / T2 / T3 | Equal mean baseline → candidate | Δ |',
           '|---|---|---|---:|---:|']
    for f,rec in results.items():
        a=np.array([s['base'] for s in rec])
        b=np.array([s['candidate'] for s in rec])
        rows.append(f'| {f} | '+ ' / '.join(f'{x:.3f}' for x in a)+' | '+' / '.join(f'{x:.3f}' for x in b)+f' | {a.mean():.3f} → {b.mean():.3f} | {(b-a).mean():+.3f} |')
    reserve=np.mean([np.mean([s['paired']['delta_mean'] for s in results[str(i)]]) for i in (2,3)])
    rows+=['',f'Reserve equal-mean OCF change {reserve:+.4f}. Local CV uses four repeats per Task 1 session, compared with twenty on test. The Task 3 canonical folds overlap in session/trial coverage. No leaderboard measurement was made.']
    (HOME_RUN/'RESULTS.md').write_text('\n'.join(rows)+'\n')


if __name__=='__main__':
    summarize()
