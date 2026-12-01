import argparse
import json
import numpy as np
from scripts.exp42_permutation import marginals
from scripts.exp40_expected_utility import utility
from scripts.exp35_residual_metric import view
from scripts.exp32_promoted import read_recording,latency_features,prepare_stimuli
from scripts.supervise_exp32 import RUNS
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def run(fold,tasks):
    p=load_paths()
    out=RUNS/'exp42_permutation'
    pics=np.load(p.official/'train/pictures.npz')['images']
    pix=((pics>=128)*255).astype('B')
    sp=make_fold_splits(pics,seed=0)[fold]
    ids=sp.seen_targets
    assert (len(ids),len(sp.unseen_targets),3*len(ids))==(2408,340,7224)
    expected=utility(pix,ids,fold,RUNS/'exp40_expected_utility')
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    entries=json.loads((p.official/'catalog.json').read_text())['blocks']
    from zipfile import BadZipFile
    memo=ExactPairOCFMemo(RUNS/'exp32_closed'/'exact_pairs.npz')
    try:
        recent=ExactPairOCFMemo(RUNS/'exp40_expected_utility'/'exact_pairs.npz')
        memo._dict.update(recent._dict)
    except (EOFError,OSError,ValueError,BadZipFile):
        pass
    memo.path=out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    results={t:[] for t in tasks}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(p.official,next(e for e in entries if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,n)))[0][ids] for n in [*sp.train_sessions,sp.heldout_session]]
        train=[x[:,:3] for x in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit=[latency_features(x,pr) for x,pr in zip(train,profiles)]
        for task in tasks:
            obs=[(None,latency_features(raw[-1],np.mean(profiles,0)))] if task=='t2' else [
                 (i,latency_features(x[:,3:4],pr)) for i,(x,pr) in enumerate(zip(raw[:3],profiles))]
            chosen=[];sharp=[]
            for i,q in obs:
                l=view(fit,q,kernel,i)[2]
                mc,soft,tv=marginals(l,.20,seed=4200+fold*20+mi*5+(i or 0))
                print(fold,mouse,task,i,'chain TV',round(tv,3),flush=True)
                chosen.extend(ids[np.argmax((.75*mc+.25*soft)@expected.T,axis=1)])
                sharp.extend(ids[np.argmax(soft@expected.T,axis=1)])
            with np.load(RUNS/'exp32_challenger'/f'{task}_latency_combo_f{fold}.npz') as z:
                truth=z[f'truth{mi}'];base=z[f'scores{mi}']
            a=eval_ocf_closed_bank(np.asarray(chosen),truth,pix,memo,n_workers=6)
            b=eval_ocf_closed_bank(np.asarray(sharp),truth,pix,memo,n_workers=6)
            results[task].append([v.reshape(-1,len(ids)).mean(0) for v in (a,base,b)])
            np.savez_compressed(out/f'{task}_f{fold}_{mouse}.npz',truth=truth,pred=chosen,scores=a)
    for task,rows in results.items():
        a,b,c=np.mean(rows,axis=0)
        (out/f'{task}_f{fold}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),
            **paired_sample_bootstrap_z(a,b,seed=42),versus_sharp=paired_sample_bootstrap_z(a,c,seed=43)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,required=True)
    p.add_argument('--tasks',nargs='+',required=True)
    a=p.parse_args()
    run(a.fold,a.tasks)
