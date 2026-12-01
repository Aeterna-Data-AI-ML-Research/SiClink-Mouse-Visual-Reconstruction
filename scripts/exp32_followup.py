"""Discovery-only combinations chosen from independently positive encoding and decision changes."""
from collections import defaultdict
import json

from scripts.supervise_exp32 import HOME_RUN,RUNS,evaluate,event,wait_path


def main():
    # This lane starts with the costlier likelihood experiments.
    for f in (0,1):
        for path in (HOME_RUN/f't1_base_f{f}.json',RUNS/'exp32_closed'/f't3_base_f{f}.json'):
            if not wait_path(path):
                return
    for task,arms,out in [(['t1','t2','t3'],['gaussian'],'exp32_gaussian'),
                          (['t1','t2','t3'],['dispersion_weak','dispersion'],'exp32_dispersion')]:
        if not evaluate([0,1],task,arms,out,'discovery_'+out):
            return
    for flag in ('cpu_discovery_done','neural_discovery_done'):
        if not wait_path(HOME_RUN/flag):
            return
    by_key=defaultdict(set)
    details={}
    for task in ('t1','t2','t3'):
        enc={'metric':'exp32_overnight' if task=='t1' else 'exp32_closed',
             'local':'exp32_local','edge':'exp32_edges','patch':'exp32_edges'}
        dec={'dispersion':'exp32_dispersion','dispersion_weak':'exp32_dispersion','gaussian':'exp32_gaussian'}
        if task=='t1':
            dec.update(joint='exp32_overnight',within='exp32_overnight')
        if task=='t2':
            dec.update(transport='exp32_transport',transport_full='exp32_transport')
        if task=='t3':
            dec['rank8']='exp32_rank8'
        for mi in range(2):
            def choose(options):
                choices=[]
                for arm,root in options.items():
                    paths=[RUNS/root/f'{task}_{arm}_f{f}.json' for f in (0,1)]
                    if all(p.exists() for p in paths):
                        d=[json.loads(p.read_text())[mi]['delta_mean'] for p in paths]
                        if min(d)>0:
                            choices.append((sum(d)/2,arm))
                return max(choices,default=(0,None))[1]
            e,d=choose(enc),choose(dec)
            details[f'{task}/mice{mi+1}']=[e,d]
            if e and d:
                by_key[e,d].add(task)
    (HOME_RUN/'discovery_combinations.json').write_text(json.dumps(details,indent=2))
    for (e,d),tasks in by_key.items():
        if not evaluate([0,1],sorted(tasks),[e],'exp32_refined','combine_'+e+'_'+d,['--decoder',d]):
            return
    (HOME_RUN/'followup_done').touch()


if __name__=='__main__':
    main()
