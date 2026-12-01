"""Prospective four-session test of the frozen Task 1 policy on additional unseen glyphs."""
import json
import numpy as np
from scripts.run_exp32_overnight import rich_features,predictions,load_train
from scripts.supervise_exp32 import HOME_RUN,RUNS
from siclink.paths import load_paths
from siclink.validation import make_fold_splits,FoldSplit
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z


def main():
    p=load_paths()
    pics=np.load(p.official/'train/pictures.npz')['images']
    pix=(pics>=128).astype('B')*255
    f=rich_features(pix.astype('f')/255)
    split=make_fold_splits(pics,seed=0)
    pool=np.setdiff1d(np.arange(len(pics)),np.concatenate([s.unseen_targets for s in split]))
    reserved=np.random.default_rng(3205).permutation(pool)
    assert len(reserved)>=680
    plan=json.loads((HOME_RUN/'frozen_plan.json').read_text())
    arms=[plan[f't1/mice{i}']['arm'] for i in (1,2)]
    if any(a.startswith('spatial') or a=='latent_gauss' for a in arms):
        print('The frozen neural embedding requires a separately trained four-session model. Skipping supplemental test.',flush=True)
        return
    blocks=load_train(p.official)
    out=RUNS/'exp32_repeatability'
    out.mkdir(exist_ok=True)
    memo=ExactPairOCFMemo(HOME_RUN/'exact_pairs.npz')
    memo.path=out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    edges=early=None
    if any(a.split('__')[0] in ('edge','patch','local') for a in arms):
        from scripts.exp32_glyph_banks import edge_maps
        edges=edge_maps(pix.astype('f')/255)
    if any('early_state' in a for a in arms):
        from scripts.exp32_state import early_sessions
        early=early_sessions(p.official)
    rows=[]
    for j in range(2):
        u=reserved[j*340:(j+1)*340]
        ids=np.setdiff1d(np.arange(len(pics)),u)
        s=FoldSplit(4+j,u,ids,'session4',['session1','session2','session3'],{})
        reference={}
        candidate={}
        for arm_name in dict.fromkeys(['base',*arms]):
            bits=arm_name.split('__')
            kwargs=dict(edges=edges,early=early,fit_sessions=4,fit_repeats=4)
            if len(bits)==2:
                kwargs['decoder']=bits[1]
            task_blocks=blocks
            if bits[0]=='latency_gauss':
                from scripts.exp32_latency import blocks as aligned_blocks
                task_blocks=aligned_blocks(p.official,s,4,4)
            pairs=predictions(f,pics,s,task_blocks,4+j,bits[0],['t1'],**kwargs)['t1']
            for mi,(pred,truth) in enumerate(pairs):
                if arm_name!='base' and arm_name!=arms[mi]:
                    continue
                assert len(pred)==4*340 and np.array_equal(np.unique(truth),np.sort(u))
                raw=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=6)
                ix=np.argsort(truth.reshape(4,340),axis=1)
                vals=np.take_along_axis(raw.reshape(4,340),ix,axis=1).mean(0)
                if arm_name=='base':
                    reference[mi]=vals
                if arm_name==arms[mi]:
                    candidate[mi]=vals
        a=np.mean([reference[i] for i in (0,1)],axis=0)
        b=np.mean([candidate[i] for i in (0,1)],axis=0)
        rows.append(dict(split=j,reference=float(a.mean()),candidate=float(b.mean()),**paired_sample_bootstrap_z(b,a,seed=3205+j)))
        print(rows[-1],flush=True)
        (out/'results.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
