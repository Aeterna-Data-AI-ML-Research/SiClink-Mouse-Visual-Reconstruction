"""Transfer the frozen policy to the full 2,748-candidate known-glyph bank."""
import hashlib
import json
import numpy as np
from scripts.exp32_radicals import RadicalAtlas
from scripts.exp32_latency import blocks as aligned_blocks
from scripts.run_exp32_overnight import load_train,rich_features,predictions
from scripts.supervise_exp32 import HOME_RUN,RUNS
from siclink.paths import load_paths
from siclink.validation import make_fold_splits,FoldSplit
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z


def main():
    paths=load_paths()
    out=RUNS/'exp32_testlike'
    out.mkdir(exist_ok=True)
    pics=np.load(paths.official/'train/pictures.npz')['images']
    pixels=((pics>=128)*255).astype('B')
    ids=np.arange(len(pics))
    f=rich_features(pixels.astype('f')/255)
    folds=make_fold_splits(pics,seed=0)
    blocks=load_train(paths.official)
    memo=ExactPairOCFMemo(HOME_RUN/'exact_pairs.npz')
    for d in ['exp32_closed','exp32_confirm','exp32_state','exp32_refined','exp32_challenger']:
        source=RUNS/d/'exact_pairs.npz'
        if source.exists():
            memo._dict.update(ExactPairOCFMemo(source)._dict)
    memo.path=out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    plan=json.loads((HOME_RUN/'frozen_plan.json').read_text())
    challenger=(HOME_RUN/'challenger_results.json').exists()
    # Four independent held days for T2, two new held-repeat definitions for T3.
    for task,index in [('t2',i) for i in (2,3,0,1)]+[('t3',i) for i in (0,1)]:
        dest=out/f'{task}_{index}.json'
        if dest.exists():
            continue
        s=folds[index] if task=='t2' else folds[0]
        split=FoldSplit(index,np.empty(0,dtype=int),ids,s.heldout_session,s.train_sessions,{})
        sessions,repeats=(3,4) if task=='t2' else (4,3)
        order=None if task=='t2' else [r for r in range(4) if r!=index]+[index]
        choices=[plan[f'{task}/mice{i}']['arm'] for i in (1,2)]
        if any(a.startswith('spatial') or a=='latent_gauss' for a in choices):
            raise RuntimeError('Full-bank transfer requires a dedicated neural refit for the selected policy.')
        arms=list(dict.fromkeys(['base',*choices]+(['latency_combo'] if challenger else [])))
        aligned=None
        early=None
        edges=None
        scores={}
        for arm in arms:
            root,*tail=arm.split('__')
            if root in ('local','edge','patch') and edges is None:
                from scripts.exp32_glyph_banks import edge_maps
                edges=edge_maps(pixels.astype('f')/255)
            if 'early_state' in arm and early is None:
                from scripts.exp32_state import early_sessions
                early=early_sessions(paths.official)
            atlas=None
            parts={'posterior_glyph':(.2,np.inf),'posterior_parts':(.45,.008),'radicals':(.2,.03)}
            if root in parts or (root=='latency_combo' and task=='t3'):
                atlas=RadicalAtlas(pixels,ids,*parts.get(root,(.20,.03)))
            b=blocks
            if root in ('latency_gauss','latency_combo'):
                if aligned is None:
                    aligned=aligned_blocks(paths.official,split,sessions,repeats,order)
                b=aligned
            groups=predictions(f,pics,split,b,index,root,[task],edges=edges,early=early,
                               decoder=tail[0] if tail else None,fit_sessions=sessions,fit_repeats=repeats,
                               atlas=atlas,expanded=True,repeat_order=order)[task]
            bank=pixels if atlas is None else atlas.bank()
            local=memo
            if len(bank)>len(pixels):
                key=hashlib.blake2b(bank[len(pixels):].tobytes(),digest_size=6).hexdigest()
                local=ExactPairOCFMemo(out/f'{task}_{index}_{root}_{key}.npz')
                local._dict.update(memo._dict)
            scores[arm]=[]
            for mi,(pred,truth) in enumerate(groups):
                assert len(truth)==len(pred)==(2748 if task=='t2' else 10992)
                assert np.array_equal(truth,np.tile(ids,1 if task=='t2' else 4))
                vals=eval_ocf_closed_bank(pred,truth,bank,local,n_workers=6)
                scores[arm].append(vals.reshape(-1,len(ids)).mean(0))
        base=np.mean(scores['base'],0)
        result={}
        policies={'primary':np.mean([scores[arm][mi] for mi,arm in enumerate(choices)],0)}
        if challenger:
            policies['secondary']=np.mean(scores['latency_combo'],0)
        for name,candidate in policies.items():
            result[name]=dict(task=task,held=s.heldout_session if task=='t2' else index,per_mouse=2748 if task=='t2' else 10992,
                              base=float(base.mean()),candidate=float(candidate.mean()),**paired_sample_bootstrap_z(candidate,base,seed=3209+index))
        if challenger:
            result['paired_secondary_vs_primary']=paired_sample_bootstrap_z(policies['secondary'],policies['primary'],seed=3209+index)
        dest.write_text(json.dumps(result,indent=2))
        print(dest.name,[(k,round(v['delta_mean'],3)) for k,v in result.items()],flush=True)


if __name__=='__main__':
    main()
