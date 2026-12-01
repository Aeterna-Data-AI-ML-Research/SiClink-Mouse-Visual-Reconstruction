"""Cross-fitted conditional ranking inside the released decoder's 200 candidates."""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from scripts.exp62_research import (RUNS,read_recording,prepare_stimuli,view,time_bank,
    time_components,score_time,corrected_utility,posterior,add_evidence,ExactPairOCFMemo,
    eval_ocf_closed_bank,load_paths,make_fold_splits,paired_sample_bootstrap_z)
from siclink.exp28_krr_assign.baseline import load_block

OUT=RUNS/'exp65_task3_top200'
def features(fit,days,q,y,j,kernel,filters,k=200):
    query,template,main=view(fit,q,kernel,j)
    temporal=score_time(days,filters,y,kernel,j)
    p=posterior(add_evidence(main,temporal,.35),.36)
    k=min(k,len(p))
    ix=np.argpartition(p,-k,axis=1)[:,-k:]
    rows=np.arange(len(p))[:,None]
    log_prior=np.log(np.maximum(p[rows,ix],1e-28))
    # Use single-trial exemplar agreement and temporal/likelihood disagreement.
    # All candidate-specific features are indexed by the original shortlist.
    x=2*np.sqrt(fit[j]+.375)
    mu=x.mean((0,1));sd=np.maximum(x.std((0,1)),.10)
    z=(x-mu)/sd
    obs=(2*np.sqrt(q[:,0]+.375)-mu)/sd
    scores=np.stack([(obs@z[:,r].T)[rows,ix] for r in range(z.shape[1])])
    data=[log_prior,main[rows,ix],temporal[rows,ix],(query@template.T)[rows,ix],
          scores.mean(0),scores.max(0),scores.std(0)]
    return p,ix,log_prior,np.stack([(v-v.mean(1,keepdims=True))/np.maximum(v.std(1,keepdims=True),1e-6) for v in data],axis=-1).astype('f')

def train_ranker(train,profiles,kernel):
    batches=[]
    for hold in range(3):
        # Even the latency profile is estimated without the inner query repeat.
        source=[np.delete(x,hold,axis=1) for x in train]
        prof=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in source]
        pairs=[time_bank(x,p) for x,p in zip(source,prof)]
        fit=[v[0] for v in pairs];days=[v[1] for v in pairs];filters=time_components(days,'t3')
        for j,(x,p) in enumerate(zip(train,prof)):
            q,y=time_bank(x[:,hold:hold+1],p)
            _,ix,offset,data=features(fit,days,q,y,j,kernel,filters)
            positive=ix==np.arange(len(ix))[:,None]
            kept=positive.any(1)
            batches.append((offset[kept],data[kept],positive[kept].argmax(1)))
    n=sum(len(v) for v,_,_ in batches)
    def objective(w):
        loss=0.;grad=np.zeros_like(w)
        for offset,x,target in batches:
            logits=offset+x@w
            r=np.arange(len(x))
            loss+=np.sum(logsumexp(logits,axis=1)-logits[r,target])
            prob=softmax(logits,axis=1);prob[r,target]-=1
            grad+=np.einsum('ij,ijk->k',prob,x)
        return loss/n+.05*(w@w),grad/n+.1*w
    result=minimize(objective,np.zeros(batches[0][1].shape[-1]),jac=True,method='L-BFGS-B')
    assert result.success,result.message
    return result.x,n

def update(p,ix,log_prior,data,w):
    rows=np.arange(len(p))[:,None]
    revised=log_prior+.5*(data@w)
    choices=np.take_along_axis(ix,np.argpartition(revised,-100,axis=1)[:,-100:],axis=1)
    original=np.take_along_axis(ix,np.argpartition(log_prior,-100,axis=1)[:,-100:],axis=1)
    mass=p[rows,ix].sum(1,keepdims=True)
    # Reserve the original probability floor for every shortlisted glyph.
    # This preserves membership of the top 200 as well as its probability mass.
    floor=p[rows,ix].min(1,keepdims=True)
    scaled=softmax(revised,axis=1)
    newfloor=scaled.min(1,keepdims=True)
    spread=scaled-newfloor
    probs=p.copy()
    probs[rows,ix]=floor+(mass-ix.shape[1]*floor)*spread/np.maximum(spread.sum(1,keepdims=True),1e-20)
    np.testing.assert_allclose(probs.sum(1),1,atol=1e-5)
    return probs,original,choices

def run(f):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets;n=len(ids)
    assert (len(sp.unseen_targets),n,3*n)==(340,2408,7224)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z: utility=corrected_utility(u,dict(z))
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp50_reliable_time'/'pairs.npz');memo.path=OUT/f'pairs_f{f}.npz'
    if memo.path.exists():memo.load()
    all_rows=[];report={}
    for mouse in ('mice1','mice2'):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        train=[x[:,:3] for x in raw]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        w,inner_n=train_ranker(train,profiles,kernel)
        pairs=[time_bank(x,p) for x,p in zip(train,profiles)]
        fit=[v[0] for v in pairs];days=[v[1] for v in pairs];filters=time_components(days,'t3')
        pred=[];control=[];metrics=[]
        for j,(x,prof) in enumerate(zip(raw,profiles)):
            q,y=time_bank(x[:,3:4],prof)
            p,ix,offset,data=features(fit,days,q,y,j,kernel,filters)
            revised,old,new=update(p,ix,offset,data,w)
            control.extend(ids[np.argmax(p@utility.T,axis=1)])
            pred.extend(ids[np.argmax(revised@utility.T,axis=1)])
            metrics.append([np.any(v==np.arange(n)[:,None],axis=1) for v in (ix,old,new)])
        with np.load(RUNS/'exp50_reliable_time'/f't3_0.35_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(control,z['pred']);truth=z['truth'];base=z['scores']
        score=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=6)
        hits,old,new=np.concatenate(metrics,axis=1)
        assert len(score)==len(old)==7224
        np.savez_compressed(OUT/f'f{f}_{mouse}.npz',truth=truth,pred=pred,score=score,base=base,base100=old,new100=new,top200=hits)
        all_rows.append([v.reshape(3,n).mean(0) for v in (score,base,new,old)])
        report[mouse]=dict(inner_queries=inner_n,weights=w.tolist(),gained=int((new&~old).sum()),lost=int((old&~new).sum()),top200=float(hits.mean()))
        print(f,mouse,flush=True)
    score,base,new,old=np.mean(all_rows,axis=0)
    for name,a,b in [('ocf',score,base),('recall100',100*new,100*old)]:
        report[name]=dict(baseline=float(b.mean()),reranked=float(a.mean()),**paired_sample_bootstrap_z(a,b,seed=65+f))
    (OUT/f'f{f}.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    # Use a repeatable mini-gallery from demo spikes to exercise shortlist conservation.
    root=load_paths().demo
    b=load_block(root/'train/mice1/session1.npz',134)
    v=np.resize(b['X'],(208,16));p=softmax(v@v.T/100,axis=1)
    ix=np.argpartition(p,-200,axis=1)[:,-200:]
    prior=np.log(p[np.arange(len(p))[:,None],ix])
    revised,old,new=update(p,ix,prior,np.zeros((*ix.shape,1)),np.zeros(1))
    # Uniform/tied rows have zero residual mass.
    np.testing.assert_allclose(p,revised,atol=1e-5)
    for f in (0,1):run(f)
