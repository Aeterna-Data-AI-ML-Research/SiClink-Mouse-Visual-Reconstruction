"""Full candidate-bank confirmation of the promoted image decision."""
import argparse
import json
import numpy as np
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_latency import WINDOWS
from scripts.exp32_promoted import read_recording,latency_features
from scripts.exp35_residual_metric import view
from scripts.run_exp32_overnight import make_kernel,rich_features
from scripts.run_exp29_gain39_timing import gain_ll
from scripts.supervise_exp32 import RUNS
from siclink.exp28_krr_assign.features import krr,reliability,assign
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths


def counts(raw):
    return np.stack([raw[:,:,:,a:b].sum(3) for a,b in WINDOWS],axis=3).reshape(*raw.shape[:2],-1)


def base_logits(fit,obs,kernel,session):
    means=[x.mean(1) for x in fit]
    if session is None:
        m=np.mean(means,0)
        r=.75*krr(m,kernel)[0]+.25*m
        total=obs.sum(1)
        r*=np.clip((total.mean(0)/obs.shape[1]+.001)/(r.mean(0)+.001),.25,4)
        w=reliability(m,np.mean([x[:,0] for x in fit],0),kernel,power=.75)
        return gain_ll(total,r,w)
    g=[np.maximum(m.mean(0),.001) for m in means]
    pool=krr(np.mean([m/d for m,d in zip(means,g)],0),kernel)[0]
    rate=.5*(krr(means[session],kernel)[0]+pool*g[session])
    w=reliability(means[session],fit[session][:,0],kernel,power=.5)
    return gain_ll(obs[:,0],rate,w)


def run(task,position,temp,factor=False,spectral=False):
    paths=load_paths()
    out=RUNS/(f'exp50_fullbank_{task}' if spectral else 'exp43_fullbank' if factor else 'exp40_fullbank')
    out.mkdir(exist_ok=True)
    dest=out/f'{task}_{position}.json'
    if dest.exists():
        return
    pix=((np.load(paths.official/'train/pictures.npz')['images']>=128)*255).astype('B')
    ids=np.arange(len(pix))
    assert len(ids)==2748
    kernel=make_kernel(rich_features(pix.astype('f')/255),ids,np.empty(0,dtype=int))
    u=np.load(RUNS/'exp40_expected_utility'/'utility_ffull.npy',mmap_mode='r')
    if factor:
        from scripts.exp43_matrix_completion import calibrator
        from scripts.exp40_portable import corrected_utility
        u=corrected_utility(u,calibrator(ids,u,RUNS/'exp43_matrix_completion','full'))
    catalog=json.loads((paths.official/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp40_expected_utility'/'exact_pairs.npz')
    prior=RUNS/'exp32_testlike'/'exact_pairs.npz'
    if prior.exists():
        from zipfile import BadZipFile
        try:
            memo._dict.update(ExactPairOCFMemo(prior)._dict)
        except (EOFError,OSError,ValueError,BadZipFile):
            pass
    if spectral:
        prior=RUNS/('exp43_fullbank' if task=='t3' else 'exp40_fullbank')/'exact_pairs.npz'
        try:
            memo._dict.update(ExactPairOCFMemo(prior)._dict)
        except (EOFError,OSError,ValueError,BadZipFile):
            pass
    memo.path=out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    values=[]
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(paths.official,next(e for e in catalog if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,f'session{d}')))[0] for d in range(1,5)]
        if task=='t2':
            train=[x for i,x in enumerate(raw) if i!=position]
            trials=[(None,raw[position])]
        else:
            train=[np.delete(x,position,axis=1) for x in raw]
            trials=[(i,x[:,position:position+1]) for i,x in enumerate(raw)]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        if spectral:
            from scripts.exp50_temporal_filters import time_bank,time_components,score_time
            from scripts.exp32_gaussian import add_evidence
            pairs=[time_bank(x,p) for x,p in zip(train,profiles)]
            aligned=[x for x,y in pairs]; days=[y for x,y in pairs]
            filters=time_components(days,task)
        else:
            aligned=[latency_features(x,p) for x,p in zip(train,profiles)]
        unaligned=[counts(x) for x in train]
        a=[];b=[]
        for session,q in trials:
            profile=np.mean(profiles,0) if session is None else profiles[session]
            if spectral:
                main,temporal=time_bank(q,profile)
                logit=add_evidence(view(aligned,main,kernel,session)[2],score_time(days,filters,temporal,kernel,session),.75 if task=='t2' else .35)
            else:
                logit=view(aligned,latency_features(q,profile),kernel,session)[2]
            chosen=np.argmax(posterior(logit,temp)@u.T,axis=1)
            baseline=assign(base_logits(unaligned,counts(q),kernel,session))
            a.append(eval_ocf_closed_bank(chosen,ids,pix,memo,n_workers=6))
            b.append(eval_ocf_closed_bank(baseline,ids,pix,memo,n_workers=6))
        assert np.size(a)==(2748 if task=='t2' else 10992)
        values.append((np.mean(a,axis=0),np.mean(b,axis=0)))
    a,b=np.mean(values,axis=0)
    res=dict(ocf=float(a.mean()),reference=float(b.mean()),temperature=temp,
             per_mouse=2748 if task=='t2' else 10992,**paired_sample_bootstrap_z(a,b,seed=400+position))
    dest.write_text(json.dumps(res,indent=2))
    print(task,position,res['delta_mean'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--task',required=True)
    p.add_argument('--position',type=int,required=True)
    p.add_argument('--temperature',type=float,required=True)
    p.add_argument('--factor',action='store_true')
    p.add_argument('--spectral',action='store_true')
    a=p.parse_args()
    run(a.task,a.position,a.temperature,a.factor,a.spectral)
