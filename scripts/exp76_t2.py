"""Apply the learned cross-recording metric to a day excluded from training."""
import json
import numpy as np
import torch
from scripts.exp76_match import OUT,train_matcher,embed,neural_features
from scripts.exp74_t2 import (RUNS,load_paths,make_fold_splits,prepare_stimuli,read_recording,
    time_bank,view,time_components,score_time,add_evidence,posterior,corrected_counts,
    ExactPairOCFMemo,eval_ocf_closed_bank,paired_sample_bootstrap_z)


def evidence(fit,days,q,y,kernel,train,trial,pictures,seed):
    l=add_evidence(view(fit,corrected_counts(fit,q,'locked'),kernel,None)[2],
                   score_time(days,time_components(days,'t2'),y,kernel,None),.75)
    sources=[neural_features(x) for x in train]
    net,stats=train_matcher(sources,pictures,seed)
    gallery=np.mean([embed(net,x,*s) for x,s in zip(sources,stats)],0)
    gallery/=np.maximum(np.linalg.norm(gallery,axis=1,keepdims=True),1e-7)
    x=neural_features(trial)
    query=embed(net,x,x.mean((0,1)),np.maximum(x.std((0,1)),.12))
    neural=query@gallery.T
    return l,add_evidence(l,neural,.15)


def run(f):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images']
    pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets
    assert (len(ids),len(sp.unseen_targets))==(2408,340)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    util=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    entries=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp74_repeat_evidence'/f'pairs{f}.npz')
    memo.path=OUT/f't2_pairs{f}.npz'
    allrows=[]
    for m,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in entries if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        tr=[x[:,:3] for x in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in tr]
        fit,days=zip(*(time_bank(x,p) for x,p in zip(tr,profiles)))
        q,y=time_bank(raw[-1],np.mean(profiles,0))
        logits=evidence(fit,days,q,y,kernel,tr,raw[-1],pix[ids],760+f*2+m)
        rows=[]
        for ls in logits:
            p=posterior(ls,.2)
            pred=ids[(p@util.T).argmax(1)]
            rows.append(eval_ocf_closed_bank(pred,ids,pix,memo,n_workers=5))
            rows.append(p.argmax(1)==np.arange(len(p)))
        with np.load(RUNS/'exp74_repeat_evidence'/f'pair_f{f}_{mouse}.npz') as old:
            np.testing.assert_array_equal(rows[0],old['control'])
        allrows.append(rows)
    base,oldhit,score,hit=np.mean(allrows,axis=0)
    r=dict(base=float(base.mean()),ocf=float(score.mean()),base_top1=float(oldhit.mean()),
           top1=float(hit.mean()),**paired_sample_bootstrap_z(score,base,seed=76+f))
    (OUT/f't2_f{f}.json').write_text(json.dumps(r,indent=2))
    print(f,r,flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    for fold in range(4):run(fold)
