"""Repeat-order, temporal reliability, and repeat-quality Task 2 ablations."""
import json,sys
from itertools import combinations
import numpy as np
from sklearn.linear_model import Ridge
from scripts.exp73_t2 import (RUNS,load_paths,make_fold_splits,prepare_stimuli,read_recording,time_bank,time_components,
    view,score_time,posterior,add_evidence,ExactPairOCFMemo,eval_ocf_closed_bank,paired_sample_bootstrap_z,transfer,prior)
OUT=RUNS/'exp74_repeat_evidence'
ARMS={'pair':['target','source','both'],'time':['temporal'],'quality':['learned','robust']}


def corrected_counts(fit,q,arm):
    source=prior(fit)
    if arm in ('source','both'):
        source=np.mean([prior([x[:,pair] for x in fit]) for pair in combinations(range(fit[0].shape[1]),2)],0)
    orders=[[0,1,2,3],[0,2,1,3],[0,3,1,2]] if arm in ('target','both') else [[0,1,2,3]]
    arrays=[transfer(source,q[:,order])[:,np.argsort(np.roll(order,-2))] for order in orders]
    return .75*q+.25*np.mean(arrays,0)


def quality_features(x,typical):
    z=np.sqrt(x+.375)
    rest=(z.sum(1,keepdims=True)-z)/(z.shape[1]-1)
    gap=np.abs(z-rest)
    rate=z.mean(2)
    return np.stack([gap.mean(2),gap.std(2),np.abs(rate-rate.mean(1,keepdims=True)),
                     np.abs(rate-typical),z.std(2)],axis=-1)


def repeat_weights(fit,q,arm):
    if arm=='robust':
        z=np.sqrt(q+.375)
        dist=np.abs(z-np.median(z,axis=1,keepdims=True)).mean(2)
        weights=1/np.maximum(dist,.02)
    else:
        xs=[];ys=[]
        for day in fit:
            for hold in range(day.shape[1]):
                source=np.delete(day,hold,axis=1)
                ref=np.sqrt(day[:,hold:hold+1]+.375)
                xs.append(quality_features(source,np.sqrt(source+.375).mean()).reshape(-1,5))
                ys.append(np.log(.01+((np.sqrt(source+.375)-ref)**2).mean(2)).ravel())
        model=Ridge(alpha=1.).fit(np.concatenate(xs),np.concatenate(ys))
        weights=np.exp(-model.predict(quality_features(q,np.sqrt(q+.375).mean()).reshape(-1,5)).reshape(q.shape[:2]))
    return np.clip(weights/weights.mean(1,keepdims=True),.5,2.)


def temporal_query(y):
    mean=y.mean(1,keepdims=True)
    noise=y.var(1,ddof=1).mean(0)
    sig=np.maximum(mean[:,0].var(0)-noise/y.shape[1],0)
    rel=sig/(sig+noise/y.shape[1]+1e-6)
    return y-.35*(1-rel)*(mean-mean.mean(0,keepdims=True))


def predict(fit,days,q,y,kernel,u,arms):
    filters=time_components(days,'t2')
    temp=score_time(days,filters,y,kernel,None)
    locked=corrected_counts(fit,q,'locked')
    ref=view(fit,locked,kernel,None)[2]
    def decode(l,t):
        return (posterior(add_evidence(l,t,.75),.2)@u.T).argmax(1)
    result={'control':decode(ref,temp)}
    for arm in arms:
        if arm=='temporal':
            result[arm]=decode(ref,score_time(days,filters,temporal_query(y),kernel,None))
        else:
            if arm in ('robust','learned'):
                w=repeat_weights(fit,q,arm)
                x=locked*(w/w.mean(1,keepdims=True))[:,:,None]
            else:
                x=corrected_counts(fit,q,arm)
            result[arm]=decode(view(fit,x,kernel,None)[2],temp)
            if arm=='both':
                perm=[2,0,3,1]
                xp=corrected_counts([a[:,::-1] for a in fit],q[:,perm],arm)[:,np.argsort(perm)]
                np.testing.assert_allclose(xp,x,rtol=1e-5,atol=2e-5)
                # Preserve the decoder's independent source-template construction.
                np.testing.assert_array_equal(result[arm],decode(view(fit,xp,kernel,None)[2],temp))
    return result


def run(f,phase):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids))==(340,2408)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp73_evidence_ladder'/f't2_pairs{f}.npz')
    memo.path=OUT/f'pairs{f}.npz'
    if memo.path.exists():memo.load()
    allrows=[]
    for mouse in ('mice1','mice2'):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        train=[x[:,:3] for x in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit,days=zip(*(time_bank(x,p) for x,p in zip(train,profiles)))
        q,y=time_bank(raw[-1],np.mean(profiles,0))
        pred=predict(fit,days,q,y,kernel,u,ARMS[phase])
        scores={k:eval_ocf_closed_bank(ids[v],ids,pix,memo,n_workers=5) for k,v in pred.items()}
        np.savez_compressed(OUT/f'{phase}_f{f}_{mouse}.npz',**scores)
        allrows.append(scores)
    control=np.mean([r['control'] for r in allrows],0)
    ref=json.loads((RUNS/'exp73_evidence_ladder'/f't2_f{f}.json').read_text())
    np.testing.assert_allclose(control.mean(),ref['candidate'],atol=1e-5)
    for arm in ARMS[phase]:
        a=np.mean([r[arm] for r in allrows],0)
        result=dict(candidate=float(a.mean()),control=float(control.mean()),mice=[float((r[arm]-r['control']).mean()) for r in allrows],
                    **paired_sample_bootstrap_z(a,control,seed=74))
        (OUT/f'{arm}_f{f}.json').write_text(json.dumps(result,indent=2))
        print(arm,f,result['delta_mean'],flush=True)


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    data=load_block(load_paths().demo/'train/mice1/session1.npz',134)['X']
    x=np.resize(data,(120,4,12)).astype('f')
    for arm in ARMS['pair']:assert np.isfinite(corrected_counts([x],x,arm)).all()
    for arm in ARMS['quality']:assert np.isfinite(repeat_weights([x],x,arm)).all()
    for f in range(4):run(f,sys.argv[1])
