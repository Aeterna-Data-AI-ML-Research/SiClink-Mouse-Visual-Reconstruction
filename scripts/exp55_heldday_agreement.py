"""Compare held-day split-half agreement in labeled sessions and the actual Task 2 day."""
import json
import sys
import numpy as np
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence
from scripts.exp32_promoted import read_recording
from scripts.exp35_residual_metric import view
from scripts.exp40_transfer import counts,base_logits
from scripts.exp50_temporal_filters import time_bank,time_components,score_time
from scripts.run_exp32_overnight import make_kernel,rich_features
from scripts.supervise_exp32 import RUNS,launch
from siclink.exp28_krr_assign.features import assign
from siclink.paths import load_paths

OUT=RUNS/'exp55_heldday_agreement'
def evaluate(pos):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    ids=np.arange(len(img));assert len(ids)==2748
    kernel=make_kernel(rich_features(pix.astype('f')/255),ids,np.empty(0,dtype=int))
    utility=np.load(RUNS/'exp40_expected_utility'/'utility_ffull.npy',mmap_mode='r')
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    results={}
    for mouse in ('mice1','mice2'):
        source=sorted([e for e in blocks if e['split']=='train' and e['mouse']==mouse],key=lambda e:e['session'])
        train=[read_recording(root,e)[0] for e in source]
        if pos<4:
            q=train.pop(pos)
        else:
            e=next(e for e in blocks if e.get('task')=='task2' and e['mouse']==mouse)
            q,_=read_recording(root,e)
        assert q.shape[:2]==(2748,4)
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        pairs=[time_bank(x,p) for x,p in zip(train,profiles)]
        aligned=[a for a,b in pairs];days=[b for a,b in pairs]
        filtered=time_components(days,'t2')
        original=[counts(x) for x in train]
        choices={'base':[],'final':[]}
        for subset in ([0,2],[1,3],[0,1,2,3]):
            raw=q[:,subset]
            main,y=time_bank(raw,np.mean(profiles,0))
            base=base_logits(original,counts(raw),kernel,None)
            logits=add_evidence(view(aligned,main,kernel,None)[2],score_time(days,filtered,y,kernel,None),.75)
            choices['base'].append(assign(base))
            choices['final'].append(np.argmax(posterior(logits,.20)@utility.T,axis=1))
        res={}
        for name,(a,b,full) in choices.items():
            chance=float(np.bincount(a,minlength=len(ids))@np.bincount(b,minlength=len(ids))/len(ids)**2)
            agree=float(np.mean(a==b))
            row=dict(agreement=agree,chance=chance,adjusted=(agree-chance)/(1-chance),
                     unique_full=int(len(np.unique(full))),half_vs_full=float(.5*((a==full).mean()+(b==full).mean())))
            if pos<4: row.update(full_identity_accuracy=float((full==ids).mean()))
            res[name]=row
        results[mouse]=res
    (OUT/f'day{pos+1}.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)>1:evaluate(int(sys.argv[1]))
    else:
        (OUT/'NOTES.md').write_text('Four repeated Task 2 trials per sample. Compare independently decoded disjoint halves and the full decision from the 39.449 method and the final notebook. Compute chance-adjusted agreement from each method’s observed output frequencies. Labeled days hold their whole session out. Real session 5 uses the same calculation without labels. This is a repeatability diagnostic, not an OCF estimator. All 2,748 glyph groups and both mice per day, no sampling.\n')
        for i in (4,0,1,2,3):
            if not launch(['scripts/exp55_heldday_agreement.py',str(i)],OUT/f'day{i+1}.log'):break
        else:(OUT/'finished').touch()
