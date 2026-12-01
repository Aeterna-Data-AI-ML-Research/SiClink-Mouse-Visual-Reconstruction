"""Stratified paired uncertainty for the benchmark's three-task equal mean."""
import json
import numpy as np
from scripts.supervise_exp32 import HOME_RUN, RUNS


def fold_gains(plan, fold, reserve_root='exp32_confirm', reference_plan=None):
    groups={}
    for task in ('t1','t2','t3'):
        root='exp32_overnight' if task=='t1' else 'exp32_closed'
        deltas=[]
        with np.load(RUNS/root/f'{task}_base_f{fold}.npz') as ref:
            for mi in range(2):
                choice=plan[f'{task}/mice{mi+1}']
                base=ref[f'scores{mi}']
                truth=ref[f'truth{mi}']
                if choice['arm']=='base':
                    value=base
                else:
                    folder=choice['root'] if fold<=1 else choice.get('reserve_root',reserve_root)
                    with np.load(RUNS/folder/f'{task}_{choice["arm"]}_f{fold}.npz') as candidate:
                        assert np.array_equal(truth,candidate[f'truth{mi}'])
                        value=candidate[f'scores{mi}']
                if reference_plan is not None:
                    control=reference_plan[f'{task}/mice{mi+1}']
                    if control['arm']!='base':
                        folder=control['root'] if fold<=1 else 'exp32_confirm'
                        with np.load(RUNS/folder/f'{task}_{control["arm"]}_f{fold}.npz') as z:
                            assert np.array_equal(truth,z[f'truth{mi}'])
                            base=z[f'scores{mi}']
                delta=value-base
                ids=np.unique(truth)
                if task=='t1':
                    assert len(delta)==len(ids)
                    clustered=delta
                else:
                    count=np.bincount(truth)
                    clustered=np.bincount(truth,weights=delta)[ids]/count[ids]
                if mi==1:
                    assert np.array_equal(ids,last_ids)
                last_ids=ids
                deltas.append(clustered)
        groups[task]=(ids,np.mean(deltas,axis=0))
    assert np.array_equal(groups['t2'][0],groups['t3'][0])
    # Cluster both mice and repeated sessions by true glyph. Shared known-glyph
    # samples are resampled together for Task 2 and Task 3, preserving covariance.
    a=groups['t1'][1]
    b=groups['t2'][1]+groups['t3'][1]
    rng=np.random.default_rng(3200+fold)
    boots=np.array([(rng.choice(a,len(a)).mean()+rng.choice(b,len(b)).mean())/3 for _ in range(4000)])
    delta=float((a.mean()+b.mean())/3)
    se=float(np.std(boots,ddof=1))
    return dict(delta=delta,z=delta/max(se,1e-12),ci95=np.quantile(boots,[.025,.975]).tolist())


def write():
    plan=json.loads((HOME_RUN/'frozen_plan.json').read_text())
    results={f:fold_gains(plan,f) for f in range(4)}
    (HOME_RUN/'clustered_equal_mean.json').write_text(json.dumps(results,indent=2))
    report=HOME_RUN/'RESULTS.md'
    body=report.read_text().split('\n## Glyph-clustered paired intervals')[0]
    rows=['', '## Glyph-clustered paired intervals','',
          'Each interval resamples glyphs, pairing both mice and all available sessions. The two known-glyph tasks share bootstrap draws. Intervals describe these recorded sessions and exclude between-session and model-selection uncertainty.',
          '', '| Fold | Equal-mean gain | 95% interval | z |','|---|---:|---:|---:|']
    for f,s in results.items():
        rows.append(f"| {f} | {s['delta']:+.3f} | {s['ci95'][0]:+.3f} to {s['ci95'][1]:+.3f} | {s['z']:.2f} |")
    report.write_text(body+'\n'.join(rows)+'\n')


if __name__=='__main__':
    write()
