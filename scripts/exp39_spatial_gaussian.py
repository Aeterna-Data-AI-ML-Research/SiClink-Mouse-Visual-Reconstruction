"""Cross-validated spatial stacking for the transformed-response Gaussian templates."""
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import solve

from scripts.exp32_glyph_banks import edge_maps
from scripts.exp32_template_stack import Mixing
from scripts.exp32_gaussian import GaussianEncoder,add_evidence,signed_templates
from scripts.exp32_day_mixture import source_weights
from scripts.exp32_promoted import read_recording,latency_features,refine_unseen
from scripts.exp32_radicals import RadicalAtlas
from scripts.run_exp32_overnight import make_kernel,rich_features
from scripts.run_exp29_gain39_timing import gain_ll
from scripts.supervise_exp32 import RUNS
from siclink.exp28_krr_assign.features import assign,krr,reliability,sqdist
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


from scripts.exp39_spatial_evidence import operator,stacked,spatial_operators,SpatialEvidence


def run(fold,tasks):
    paths=load_paths()
    out=RUNS/'exp39_spatial_gaussian'
    pics=np.load(paths.official/'train/pictures.npz')['images']
    pix=((pics>=128)*255).astype('B')
    folds=make_fold_splits(pics,seed=0)
    if fold<4:
        split=folds[fold]
        ids,u=split.seen_targets,split.unseen_targets
        days=[*split.train_sessions,split.heldout_session]
        sessions=3
        nr=3
    else:
        assert tasks==['t1']
        pool=np.setdiff1d(np.arange(len(pix)),np.concatenate([s.unseen_targets for s in folds]))
        perm=np.random.default_rng(3205).permutation(pool)
        u=perm[680+340*(fold-4):680+340*(fold-3)]
        ids=np.setdiff1d(np.arange(len(pix)),u)
        days=['session1','session2','session3','session4']
        sessions=nr=4
    assert (len(ids),len(u),len(ids)*3)==(2408,340,7224)
    bank=pix.astype('f')/255
    kernel=make_kernel(rich_features(bank),ids,u)
    ops=spatial_operators(bank,ids,u,kernel)
    atlas=RadicalAtlas(pix,ids,.20,.03) if 't3' in tasks else None
    # Atlas outputs global known IDs, or synthetic IDs above the complete image bank.
    refroot=RUNS/'exp32_challenger'
    basecache=ExactPairOCFMemo(RUNS/'exp32_overnight'/'exact_pairs.npz')
    for src in ['exp32_closed','exp32_challenger','exp32_refined','exp32_confirm']:
        cache=RUNS/src/'exact_pairs.npz'
        if cache.exists():
            basecache._dict.update(ExactPairOCFMemo(cache)._dict)
    entries=json.loads((paths.official/'catalog.json').read_text())['blocks']
    results={t:[] for t in tasks}
    vectors={t:{} for t in tasks}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(paths.official,next(e for e in entries if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,day)))[0] for day in days]
        fit_raw=[x[ids,:nr] for x in raw[:sessions]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in fit_raw]
        fit=[latency_features(x,p) for x,p in zip(fit_raw,profiles)]
        model=SpatialEvidence(fit,kernel,ops)
        means=[x.mean(1) for x in fit]
        gains=[m.mean(0) for m in means]
        pt,pu=krr(np.mean([m/np.maximum(g,.001) for m,g in zip(means,gains)],0),kernel)
        w=[reliability(m,x[:,0],kernel,power=.5) for m,x in zip(means,fit)]
        preds={}
        controls={}
        if 't1' in tasks:
            truth=[]; trials=[]
            for i in range(sessions):
                order=np.random.default_rng(3200+100*fold+10*mi+i).permutation(len(u))
                truth.append(u[order])
                trials.append(latency_features(raw[i][u[order]],profiles[i]))
            counts=[x.sum(1) for x in trials]
            rate=[.5*(krr(m,kernel)[1]+pu*g) for m,g in zip(means,gains)]
            aux=[model.score(x,i,w[i],True) for i,x in enumerate(trials)]
            pred=refine_unseen(counts,rate,w,aux,4)
            preds['t1']=u[np.concatenate(pred)],np.concatenate(truth)
            if fold>=4:
                aux=[model.likelihood(x,i,True,w[i]) for i,x in enumerate(trials)]
                controls['t1']=u[np.concatenate(refine_unseen(counts,rate,w,aux,4))]
        if 't2' in tasks:
            held=latency_features(raw[-1][ids],np.mean(profiles,0))
            counts=held.sum(1)
            m=np.mean(means,0)
            pred=.75*krr(m,kernel)[0]+.25*m
            pred*=np.clip((counts.mean(0)/4+.001)/(pred.mean(0)+.001),.25,4)
            weight=reliability(m,np.mean([x[:,0] for x in fit],0),kernel,power=.75)
            logit=add_evidence(gain_ll(counts,pred,weight),model.score(held,None,weight))
            preds['t2']=ids[assign(logit)],ids
        if 't3' in tasks:
            chosen=[]
            for i in range(3):
                obs=latency_features(raw[i][ids,3:4],profiles[i])
                rate=.5*(krr(means[i],kernel)[0]+pt*gains[i])
                logit=add_evidence(gain_ll(obs[:,0],rate,w[i]),model.score(obs,i,w[i]))
                chosen.extend(atlas.choose(logit))
            preds['t3']=np.array(chosen),np.tile(ids,3)
        for task,(selected,truth) in preds.items():
            imagebank=atlas.bank() if task=='t3' else pix
            extra=imagebank[len(pix):]
            fingerprint=hashlib.blake2b(extra.tobytes(),digest_size=6).hexdigest()
            cache=ExactPairOCFMemo(out/f'pairs_{fold}_{task}_{mi}_{fingerprint}.npz')
            cache._dict.update(basecache._dict)
            vals=eval_ocf_closed_bank(selected,truth,imagebank,cache,n_workers=6)
            if task=='t1':
                order=np.argsort(truth.reshape(sessions,340),axis=1)
                vals=np.take_along_axis(vals.reshape(sessions,340),order,axis=1).mean(0)
            if fold<4:
                with np.load(refroot/f'{task}_latency_combo_f{fold}.npz') as z:
                    assert np.array_equal(truth,z[f'truth{mi}'])
                    original=z[f'scores{mi}']
            else:
                rawscore=eval_ocf_closed_bank(controls[task],truth,pix,cache,n_workers=6)
                original=np.take_along_axis(rawscore.reshape(sessions,340),order,axis=1).mean(0)
            if task=='t3':
                vals=vals.reshape(-1,len(ids)).mean(0)
                original=original.reshape(-1,len(ids)).mean(0)
            vectors[task].update({f'pred{mi}':selected,f'truth{mi}':truth,f'scores{mi}':vals})
            results[task].append((vals,original))
            print(task,mi,round(float((vals-original).mean()),3),flush=True)
    for task,pairs in results.items():
        np.savez_compressed(out/f'{task}_spatial_latency_f{fold}.npz',**vectors[task])
        a,b=np.mean(np.asarray(pairs),axis=0)
        (out/f'{task}_f{fold}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),
                                              **paired_sample_bootstrap_z(a,b,seed=39)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,required=True)
    p.add_argument('--tasks',nargs='+',required=True)
    a=p.parse_args()
    run(a.fold,a.tasks)
