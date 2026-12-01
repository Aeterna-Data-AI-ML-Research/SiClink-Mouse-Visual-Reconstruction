"""Inference entry point for the frozen, shared-mouse latency model."""
from pathlib import Path
import json
import numpy as np
from scripts.exp32_latency import align
from scripts.exp32_gaussian import GaussianEncoder,add_evidence
from scripts.exp39_spatial_evidence import spatial_operators,SpatialEvidence
from scripts.exp50_temporal_filters import time_bank,time_components,score_time
from scripts.exp40_portable import pair_utility_matrix,corrected_utility
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_day_mixture import evidence
from scripts.exp32_radicals import RadicalAtlas
from scripts.run_exp32_overnight import rich_features,make_kernel
from scripts.run_exp29_gain39_timing import gain_ll
from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import assign,krr,reliability


def prepare_stimuli(known,candidates,spatial=False,forest=None,correction=None):
    nk=len(known)
    all_images=np.concatenate([known,candidates])
    kernel=make_kernel(rich_features(all_images.astype('f')/255),np.arange(nk),np.arange(nk,len(all_images)))
    if spatial:
        kernel['spatial_ops']=spatial_operators(all_images.astype('f')/255,np.arange(nk),np.arange(nk,len(all_images)),kernel)
    if forest is not None:
        kernel['image_utility']=pair_utility_matrix(known,forest)
        if correction is not None:
            kernel['single_trial_utility']=corrected_utility(kernel['image_utility'],correction)
            kernel['open_utility']=pair_utility_matrix(candidates,forest)
    return kernel,RadicalAtlas(known,np.arange(nk),.20,.03)


def latency_features(raw,profile):
    shape=raw.shape
    aligned,_=align(raw.reshape(-1,*shape[-2:]),profile)
    return aligned.reshape(shape[0],shape[1],-1)


def refine_unseen(counts,rates,weights,extra,n_repeat,return_logits=False):
    logits=[None]*len(counts)
    assignment=[assign(add_evidence(gain_ll(c,r,w),g,1.5)) for c,r,w,g in zip(counts,rates,weights,extra)]
    for sweep in range(20):
        changed=0
        for i in range(len(counts)):
            empirical=np.zeros_like(rates[i])
            for j in range(len(counts)):
                if i==j:
                    continue
                aligned=np.empty_like(rates[i])
                aligned[assignment[j]]=counts[j]/n_repeat
                empirical+=aligned*((counts[i].mean(0)+.001)/(counts[j].mean(0)+.001))
            mix=.8*rates[i]+.2*empirical/(len(counts)-1)
            logits[i]=add_evidence(gain_ll(counts[i],mix,weights[i]),extra[i],1.5)
            current=assign(logits[i])
            changed+=np.count_nonzero(current!=assignment[i])
            assignment[i]=current
        if not changed:
            break
    return (assignment,logits) if return_logits else assignment


def predict_recordings(train,task1,task2,task3,kernel,atlas,candidates):
    """Arrays have dimensions glyph/sample, repeat, unit, 10-ms bin."""
    profiles=[raw.reshape(-1,*raw.shape[-2:]).mean(0) for raw in train]
    spectral='open_utility' in kernel
    if spectral:
        aligned=[time_bank(raw,p) for raw,p in zip(train,profiles)]
        fit=[x for x,_ in aligned]
        days=[y for _,y in aligned]
    else:
        fit=[latency_features(raw,p) for raw,p in zip(train,profiles)]
    means=[x.mean(1) for x in fit]
    gains=[m.mean(0) for m in means]
    weights=[reliability(m,x[:,0],kernel,power=.5) for m,x in zip(means,fit)]
    pooled=np.mean([m/np.maximum(g,.001) for m,g in zip(means,gains)],0)
    pt,pu=krr(pooled,kernel)
    known_rates=[]
    unseen_rates=[]
    for m,g in zip(means,gains):
        t,u=krr(m,kernel)
        known_rates.append(.5*(t+pt*g))
        unseen_rates.append(.5*(u+pu*g))
    gaussian=SpatialEvidence(fit,kernel,kernel["spatial_ops"]) if "spatial_ops" in kernel else GaussianEncoder(fit,kernel)

    open_trials=[latency_features(raw,p) for raw,p in zip(task1,profiles)]
    counts=[q.sum(1) for q in open_trials]
    if "spatial_ops" in kernel:
        aux=[gaussian.score(q,i,weights[i],True) for i,q in enumerate(open_trials)]
    else:
        aux=[gaussian.likelihood(q,i,True,weights[i]) for i,q in enumerate(open_trials)]
    nr=open_trials[0].shape[1]
    if 'open_utility' in kernel:
        _,logits=refine_unseen(counts,unseen_rates,weights,aux,nr,return_logits=True)
        open_ids=[np.argmax(posterior(x,.22)@kernel['open_utility'].T,axis=1) for x in logits]
    else:
        open_ids=refine_unseen(counts,unseen_rates,weights,aux,nr)
    first=[candidates[a] for a in open_ids]

    profile=np.mean(profiles,axis=0)
    if spectral:
        held,held_time=time_bank(task2,profile)
    else:
        held=latency_features(task2,profile)
    m=np.mean(means,axis=0)
    pred=.75*krr(m,kernel)[0]+.25*m
    w=reliability(m,np.mean([x[:,0] for x in fit],axis=0),kernel,power=.75)
    counts=held.sum(1)
    pred*=np.clip((counts.mean(0)/held.shape[1]+.001)/(pred.mean(0)+.001),.25,4)
    loglik=add_evidence(gain_ll(counts,pred,w),evidence(fit,held,kernel,w))
    if spectral:
        loglik=add_evidence(loglik,score_time(days,time_components(days,'t2'),held_time,kernel,None),.75)
        single_filters=time_components(days,'t3')
    utility=kernel.get('image_utility')
    selected=assign(loglik) if utility is None else np.argmax(posterior(loglik,.20)@utility.T,axis=1)
    second=atlas.pixels[selected]

    third=[]
    for i,(raw,p,r,w) in enumerate(zip(task3,profiles,known_rates,weights)):
        if spectral:
            trial,trial_time=time_bank(raw,p)
        else:
            trial=latency_features(raw,p)
        assert trial.shape[1]==1
        loglik=add_evidence(gain_ll(trial[:,0],r,w),gaussian.likelihood(trial,i,False,w))
        if spectral:
            loglik=add_evidence(loglik,score_time(days,single_filters,trial_time,kernel,i),.35)
        if utility is None:
            selected=atlas.choose(loglik)
            third.append(atlas.bank()[selected])
        else:
            selected=np.argmax(posterior(loglik,.36)@kernel.get('single_trial_utility',utility).T,axis=1)
            third.append(atlas.pixels[selected])
    return first,second,third


def read_recording(root,entry):
    d=load_block(root/entry['path'],entry['n_units'],windows=[(i,i+1) for i in range(25)])
    bins=d['X'].reshape(-1,entry['n_units'],25)
    if entry['split']=='train':
        order=np.lexsort((d['ids'].astype(str),d['y']))
        assert np.array_equal(d['y'][order],np.repeat(np.arange(2748),4))
        return bins[order].reshape(2748,4,entry['n_units'],25),None
    nrep=np.diff(d['gp'])
    assert np.all(nrep==nrep[0])
    return bins.reshape(len(d['ids']),int(nrep[0]),entry['n_units'],25),d['ids']


def predict_catalog(root,candidates,forest,correction=None):
    root=Path(root)
    catalog=json.loads((root/'catalog.json').read_text())
    known=((np.load(root/'train/pictures.npz')['images']>=128)*255).astype('B')
    assert known.shape==(2748,64,64) and candidates.shape==(340,64,64) and candidates.dtype==np.uint8
    kernel,atlas=prepare_stimuli(known,candidates,spatial=True,forest=forest,correction=correction)
    predictions={}
    for mouse in ('mice1','mice2'):
        def records(role):
            entries=sorted([e for e in catalog['blocks'] if e['mouse']==mouse and
                            (e['split'] if e['split']=='train' else e['task'])==role],key=lambda e:e['session'])
            return [read_recording(root,e) for e in entries]
        train=records('train')
        open_set=records('task1')
        day=records('task2')
        single=records('task3')
        assert (len(train),len(open_set),len(day),len(single))==(4,4,1,4)
        first,second,third=predict_recordings([x for x,_ in train],[x for x,_ in open_set],day[0][0],
                                              [x for x,_ in single],kernel,atlas,candidates)
        for batches,blocks in [(first,open_set),([second],day),(third,single)]:
            for images,(_,ids) in zip(batches,blocks):
                assert images.dtype==np.uint8 and images.shape==(len(ids),64,64)
                for image,sid in zip(images,ids):
                    key=str(sid)
                    assert key not in predictions
                    predictions[key]=image
        print(f'{mouse} decoded',flush=True)
    assert len(predictions)==30200
    return predictions
