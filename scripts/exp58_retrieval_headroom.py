"""Post-decision diagnosis of recoverable identities. Never used for fitting or inference."""
import json
import sys
import numpy as np
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence
from scripts.exp32_promoted import prepare_stimuli,read_recording
from scripts.exp35_residual_metric import view
from scripts.exp50_temporal_filters import time_bank,time_components,score_time
from scripts.supervise_exp32 import RUNS,launch
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp58_retrieval_headroom'
def run(f):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),len(ids)*3)==(340,2408,7224)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    blocks=json.loads((root/'catalog.json').read_text())['blocks']; rows={}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        train=[a[:,:3] for a in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        pairs=[time_bank(x,p) for x,p in zip(train,profiles)]
        fit=[x for x,y in pairs];days=[y for x,y in pairs]
        for t in ('t2','t3'):
            filt=time_components(days,t)
            obs=[(None,time_bank(raw[-1],np.mean(profiles,0)))] if t=='t2' else [(i,time_bank(x[:,3:4],p)) for i,(x,p) in enumerate(zip(raw[:3],profiles))]
            ranks=[];confs=[]
            for j,(q,y) in obs:
                combined=add_evidence(view(fit,q,kernel,j)[2],score_time(days,filt,y,kernel,j),.75 if t=='t2' else .35)
                p=posterior(combined,.2 if t=='t2' else .36)
                # Only now join known validation identities. The score matrix is already fixed.
                ranks.extend(1+np.sum(p>p.diagonal()[:,None],axis=1))
                confs.extend(p.max(1))
            ranks=np.array(ranks);confs=np.array(confs)
            arm='0.75' if t=='t2' else '0.35'
            with np.load(RUNS/'exp50_reliable_time'/f'{t}_{arm}_f{f}_{mouse}.npz') as z:
                score=z['scores'];truth=z['truth'];chosen=z['pred']
            np.testing.assert_array_equal(truth,np.tile(ids,len(obs)))
            head={}
            for k in (1,5,20,100):
                hit=ranks<=k
                head[k]=dict(recall=float(hit.mean()),oracle_gain=float(np.mean(hit*(100-score))))
            rows[f'{t}/{mouse}']=dict(n=len(score),utility_decision_accuracy=float(np.mean(chosen==truth)),
                exact_ocf=float(score.mean()),mean_top1_probability=float(confs.mean()),topk=head)
    (OUT/f'f{f}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)>1:run(int(sys.argv[1]))
    else:
        (OUT/'NOTES.md').write_text('Evaluation-only audit after model freeze and archive verification. Count true-glyph ranks in the balanced neural posterior. Oracle gain is the counterfactual improvement if one could replace the emitted glyph with the true image exactly when it occurs among the top k, while keeping every other decision. It uses labels and cannot be deployed. It quantifies headroom and the recall ceiling of a reranker. All folds, both mice, no subsampling.\n')
        for f in (2,3,0,1):
            if not launch(['scripts/exp58_retrieval_headroom.py',str(f)],OUT/f'f{f}.log'):break
        else:(OUT/'finished').touch()
