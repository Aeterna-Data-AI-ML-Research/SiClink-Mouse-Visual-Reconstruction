"""Require independent repeat halves to recover the same mutual cross-recording match."""
import json
import numpy as np
from scripts.exp75_multiview import (OUT,pair_scores,zrow,posterior,eval_ocf_closed_bank,paired_sample_bootstrap_z)


def evaluate(logits,splits,truth,bank,labels,actions,util,memo,fold):
    memo.path=OUT/f'stable_pairs{fold}.npz'
    truth=np.stack(truth)
    n=truth.shape[1]
    total=[np.zeros_like(s) for s in logits]
    counts=np.zeros_like(truth)
    matched=correct=0
    for i in range(len(logits)):
        for j in range(i):
            scores=[pair_scores(splits[i][h],splits[j][h]) for h in (0,1)]
            forwards=[s.argmax(1) for s in scores]
            backwards=[s.argmax(0) for s in scores]
            a=np.arange(n)
            b=forwards[0]
            ok=(b==forwards[1]) & (backwards[0][b]==a) & (backwards[1][b]==a)
            a,b=a[ok],b[ok]
            # Measured match precision is diagnostic only.
            matched+=len(a)
            correct+=int((truth[i,a]==truth[j,b]).sum())
            counts[i,a]+=1
            counts[j,b]+=1
            total[i][a]+=zrow(logits[j])[b]
            total[j][b]+=zrow(logits[i])[a]
    # Preserve every baseline posterior for which no edge survived.
    p0=[posterior(l,.22) for l in logits]
    p1=[p.copy() for p in p0]
    for i,s in enumerate(logits):
        active=counts[i]>0
        logp=np.log(np.maximum(p0[i][active],1e-28))
        revised=logp+1.5*total[i][active]/counts[i,active,None]
        revised-=revised.max(1,keepdims=True)
        post=np.exp(revised)
        p1[i][active]=post/post.sum(1,keepdims=True)
    samples=[]
    for ps in (p0,p1):
        chosen=actions[np.stack([(p@util.T).argmax(1) for p in ps])]
        ocf=eval_ocf_closed_bank(chosen,truth,bank,memo,n_workers=5).reshape(truth.shape)
        samples.append(np.take_along_axis(ocf,np.argsort(truth,axis=1),axis=1).mean(0))
    old,new=samples
    r=dict(ocf=float(new.mean()),control=float(old.mean()),links=matched,correct=correct,
           active=int((counts>0).sum()),queries=int(counts.size),**paired_sample_bootstrap_z(new,old,seed=750+fold))
    (OUT/f'stable_f{fold}.json').write_text(json.dumps(r,indent=2))
    print('stable',fold,r,flush=True)
