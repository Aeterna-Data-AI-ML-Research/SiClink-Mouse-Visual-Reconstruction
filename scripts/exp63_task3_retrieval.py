"""Complementary whole-bank retrieval from first-spike latencies and population order."""
import json
import numpy as np
from scipy.stats import rankdata
from scripts.exp62_research import (RUNS, read_recording, prepare_stimuli, view, time_bank,
    time_components, score_time, corrected_utility, posterior, add_evidence, signed_templates,
    ExactPairOCFMemo,eval_ocf_closed_bank,load_paths,make_fold_splits,paired_sample_bootstrap_z)

OUT=RUNS/'exp63_task3_retrieval'

def features(raw):
    onset=raw[...,4:20]>0
    fired=onset.any(-1)
    first=np.where(fired,onset.argmax(-1),16)
    order=rankdata(first,axis=-1,method='average')/np.maximum(fired.sum(-1,keepdims=True),1)
    # Each cell votes for an absolute first-spike window and a relative firing quartile.
    a=np.minimum(first//3,5)
    a=np.where(fired,a,6)
    b=np.where(fired,np.minimum((order*4).astype(int),3),4)
    return np.eye(7,dtype='f')[a],np.eye(5,dtype='f')[b]

def latency_score(source,query,j,kernel):
    weights=np.full(len(source),.45/len(source))
    weights[j]+=.55
    total=0
    for axis,q in enumerate(features(query)):
        raw=np.tensordot(weights,np.stack([x[axis].mean(1) for x in source]),1)
        n,units,k=raw.shape
        prior=raw.mean(0)
        smooth=signed_templates(raw.reshape(n,-1),kernel)[0].reshape(raw.shape)
        probs=np.maximum(.20*raw+.50*smooth+.30*prior,.002)
        probs/=probs.sum(-1,keepdims=True)
        score=q[:,0].reshape(n,-1)@np.log(probs).reshape(n,-1).T
        total+=score*(1 if axis==0 else .5)
    return total

def top(p,k):
    return np.argpartition(p,-k,axis=1)[:,-k:]

def run(f,event_model=None):
    out=OUT if event_model is None else event_model[2]
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets;n=len(ids)
    assert (len(sp.unseen_targets),n,3*n)==(340,2408,7224)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z: utility=corrected_utility(u,dict(z))
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp50_reliable_time'/'pairs.npz');memo.path=out/f'pairs_f{f}.npz'
    if memo.path.exists():memo.load()
    metrics=[]; vectors=[]
    for mouse in ('mice1','mice2'):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        train=[x[:,:3] for x in raw]; profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        pairs=[time_bank(x,p) for x,p in zip(train,profiles)]
        fit=[x for x,y in pairs]; days=[y for x,y in pairs]; filters=time_components(days,'t3')
        if event_model is None:
            source=[features(x) for x in train]
        else:
            entries=[next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)) for s in sp.train_sessions]
            events=[event_model[0](root/e['path'],e['n_units'])[ids] for e in entries]
            source=[x[:,:3] for x in events]
        decisions={k:[] for k in ('control','fusion','quota')}
        for j,x in enumerate(raw):
            trial=x[:,3:4]; q,y=time_bank(trial,profiles[j])
            l=add_evidence(view(fit,q,kernel,j)[2],score_time(days,filters,y,kernel,j),.35)
            early=latency_score(source,trial,j,kernel) if event_model is None else event_model[1](source,events[j][:,3:4],j,kernel)
            base=posterior(l,.36); other=posterior(early,.36)
            fused=posterior(add_evidence(l,early,.25 if event_model is None else .12),.36)
            rows=np.arange(n)[:,None]
            keep=top(base,80); novel=other.copy();novel[rows,keep]=-1
            quota=np.concatenate([keep,top(novel,20)],axis=1)
            hit=lambda idx: np.any(idx==rows,axis=1)
            hits=hit(top(base,100)); added=hit(top(other,100))
            metrics.append(dict(base=hits.mean(),independent=added.mean(),fusion=hit(top(fused,100)).mean(),
                quota=hit(quota).mean(),union=(hits|added).mean(),base200=hit(top(base,200)).mean(),
                recovered=(~hits&hit(quota)).mean(),displaced=(hits&~hit(quota)).mean()))
            masked=np.zeros_like(fused);masked[rows,quota]=fused[rows,quota]
            masked/=masked.sum(1,keepdims=True)
            for key,p in [('control',base),('fusion',fused),('quota',masked)]:
                decisions[key].extend(ids[np.argmax(p@utility.T,axis=1)])
        with np.load(RUNS/'exp50_reliable_time'/f't3_0.35_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(decisions.pop('control'),z['pred']);truth=z['truth'];base=z['scores']
        result={'truth':truth,'base':base}
        for key,pred in decisions.items():
            result[key]=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=6)
            result[key+'_pred']=pred
        np.savez_compressed(out/f'f{f}_{mouse}.npz',**result)
        vectors.append([result[k].reshape(-1,n).mean(0) for k in ('base','fusion','quota')])
    base,fusion,quota=np.mean(vectors,0)
    summary=dict(recall={k:float(np.mean([m[k] for m in metrics])) for k in metrics[0]},
                 base_ocf=float(base.mean()))
    for k,y in [('fusion',fusion),('quota',quota)]:
        summary[k]=dict(ocf=float(y.mean()),**paired_sample_bootstrap_z(y,base,seed=63+f))
    (out/f'f{f}.json').write_text(json.dumps(summary,indent=2))
    print(f,summary,flush=True)

if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    demo=load_block(load_paths().demo/'train/mice1/session1.npz',134,[(i,i+1) for i in range(25)])
    sample=demo['X'].reshape(-1,1,134,25)
    assert all(np.all(v.sum(-1)==1) for v in features(sample))
    for fold in range(4):run(fold)
