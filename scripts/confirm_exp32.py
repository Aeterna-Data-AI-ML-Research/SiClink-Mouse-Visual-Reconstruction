"""Freeze discovery choices per task/mouse and test them on reserve folds."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.supervise_exp32 import HOME_RUN, RUNS, event, evaluate, train, wait_path
from siclink.paired_gate import paired_sample_bootstrap_z

DISCOVERY=('exp32_overnight','exp32_closed','exp32_local','exp32_edges','exp32_transport','exp32_neural_eval',
           'exp32_rank8','exp32_gaussian','exp32_dispersion','exp32_refined','exp32_state')


def select():
    result={}
    for task in ('t1','t2','t3'):
        candidates=[]
        for root in DISCOVERY:
            for path in (RUNS/root).glob(f'{task}_*_f0.json'):
                if path.name.startswith('._') or '_base_f0' in path.name:
                    continue
                f1=path.with_name(path.name.replace('_f0.json','_f1.json'))
                if not f1.exists():
                    continue
                name=path.stem[len(task)+1:-3]
                rec=[json.loads(v.read_text()) for v in (path,f1)]
                candidates.append((root,name,rec))
        for mi in range(2):
            eligible=[]
            for root,name,records in candidates:
                rows=[r[mi] for r in records]
                gains=[r['delta_mean'] for r in rows]
                # Discovery is an invitation to confirmation. The final gate is stricter.
                if min(gains)>0 and min(r['z'] for r in rows)>=1. and np.mean(gains)>=.20:
                    eligible.append((float(np.mean(gains)),root,name,gains,[r['z'] for r in rows]))
            best=max(eligible,default=(0,None,'base',[0,0],[0,0]))
            result[f'{task}/mice{mi+1}']=dict(arm=best[2],root=best[1],discovery_gain=best[0],
                                               fold_deltas=best[3],fold_z=best[4],alternatives=len(eligible))
    return result


def execute(plan):
    # Reserve baselines are first evaluated after the policy has been written.
    for tasks,out in [(['t1'],'exp32_overnight'),(['t2','t3'],'exp32_closed')]:
        if not evaluate([2,3],tasks,['base'],out,'reserve_'+out):
            return
    chosen=defaultdict(set)
    for slot,record in plan.items():
        if record['arm']!='base':
            chosen[record['arm']].add(slot.split('/')[0])
    for name,tasks in chosen.items():
        extra=[]
        arm=name
        if '__' in name:
            arm,decoder=name.split('__')
            extra=['--decoder',decoder]
        if name.startswith('spatial'):
            match=re.fullmatch(r'spatial_e(\d+)_b([.\d]+)_s([\d-]+)(_prior)?',name)
            epoch,blend,seeds,prior=match.groups()
            seeds=seeds.split('-')
            for f in (2,3):
                for seed in seeds:
                    if not train(f,int(seed),bool(prior)):
                        return
            extra=['--epoch',epoch,'--blend',blend,'--seeds',*seeds]
            if prior:
                extra+=['--prior']
            arm='spatial'
        if not evaluate([2,3],sorted(tasks),[arm],'exp32_confirm','reserve_'+name,extra):
            return
    report(plan)


def report(plan):
    results={}
    tasks=('t1','t2','t3')
    for f in range(4):
        foldrows=[]
        for task in tasks:
            ref=RUNS/('exp32_overnight' if task=='t1' else 'exp32_closed')/f'{task}_base_f{f}.npz'
            base=np.load(ref)
            refs,values=[],[]
            for mi in range(2):
                info=plan[f'{task}/mice{mi+1}']
                original=base[f'scores{mi}'].astype('d')
                refs.append(original)
                if info['arm']=='base':
                    values.append(original)
                else:
                    directory=info['root'] if f<2 else 'exp32_confirm'
                    path=RUNS/directory/f'{task}_{info["arm"]}_f{f}.npz'
                    with np.load(path) as z:
                        assert np.array_equal(z[f'truth{mi}'],base[f'truth{mi}'])
                        values.append(z[f'scores{mi}'].astype('d'))
            a,b=np.concatenate(refs),np.concatenate(values)
            foldrows.append(dict(task=task,base=float(a.mean()),candidate=float(b.mean()),
                                 paired=paired_sample_bootstrap_z(b,a,seed=42)))
        results[str(f)]=foldrows
    (HOME_RUN/'frozen_scores.json').write_text(json.dumps(results,indent=2))
    event('completed confirm; equal-weight deltas '+str([np.mean([t['paired']['delta_mean'] for t in v]) for v in results.values()]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--test',action='store_true')
    p.add_argument('--report',action='store_true')
    args=p.parse_args()
    frozen=HOME_RUN/'frozen_plan.json'
    if args.freeze:
        if frozen.exists():
            raise RuntimeError('selection already frozen')
        with frozen.open('x') as h:
            json.dump(select(),h,indent=2)
    if args.test:
        execute(json.loads(frozen.read_text()))
    if args.report:
        report(json.loads(frozen.read_text()))
