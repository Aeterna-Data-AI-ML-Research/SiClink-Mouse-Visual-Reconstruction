"""Spend exact contour comparisons on posterior-relevant entries in the image utility."""
import argparse
import json
import numpy as np
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import prepare_stimuli,read_recording,latency_features
from scripts.exp35_residual_metric import view
from scripts.supervise_exp32 import RUNS,launch
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp45_targeted_exact'
def decide(p,utility,ids,pix,memo,limit=2048):
    # Select all cells before inspecting which image pairs were previously scored.
    # No truth labels or cache-hit information enter the budgeting rule.
    reward=p@utility.T
    n=len(ids)
    q=np.arange(n)[:,None]
    a=np.argpartition(reward,-4,axis=1)[:,-4:]
    b=np.argpartition(p,-6,axis=1)[:,-6:]
    gap=reward.max(1)[:,None]-reward[q,a]
    weight=np.exp(-gap[:,:,None]/2)*p[q,b][:,None,:]
    index=a[:,:,None]*n+b[:,None,:]
    interest=np.bincount(index.ravel(),weights=weight.ravel(),minlength=n*n)
    interest[::n+1]=0
    chosen=np.argpartition(interest,-limit)[-limit:]
    chosen=chosen[interest[chosen]>0]
    i,j=np.divmod(chosen,n)
    value=eval_ocf_closed_bank(ids[i],ids[j],pix,memo,n_workers=4)
    from scipy.sparse import coo_matrix
    correction=coo_matrix((value-utility[i,j],(i,j)),shape=(n,n)).tocsr()
    revised=reward+(correction@p.T).T
    return np.argmax(revised,axis=1),np.argmax(reward,axis=1)

def run(f,tasks):
    d=load_paths().official
    img=np.load(d/'train/pictures.npz')['images']
    pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f]
    ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),3*len(ids))==(340,2408,7224)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    utility=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    blocks=json.loads((d/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(OUT/'pairs.npz')
    for src in ['exp30_crossfit_noise','exp32_confirm','exp40_expected_utility','exp40_fixed_t3']:
        memo._dict.update(ExactPairOCFMemo(RUNS/src/'exact_pairs.npz')._dict)
    rows={t:[] for t in tasks}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(d,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        train=[a[:,:3] for a in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit=[latency_features(x,p) for x,p in zip(train,profiles)]
        for t in tasks:
            temp,src,arm=(.2,'exp40_expected_utility','sharp') if t=='t2' else (.36,'exp40_fixed_t3','fixed36')
            obs=[(None,latency_features(raw[-1],np.mean(profiles,0)))] if t=='t2' else [(j,latency_features(x[:,3:4],p)) for j,(x,p) in enumerate(zip(raw[:3],profiles))]
            pred=[];control=[]
            for j,y in obs:
                a,b=decide(posterior(view(fit,y,kernel,j)[2],temp),utility,ids,pix,memo)
                pred.extend(ids[a]);control.extend(ids[b])
            with np.load(RUNS/src/f'{t}_{arm}_f{f}_{mouse}.npz') as z:
                np.testing.assert_array_equal(z['pred'],control)
                truth=z['truth'];base=z['scores']
            vals=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=4)
            rows[t].append((vals.reshape(-1,len(ids)).mean(0),base.reshape(-1,len(ids)).mean(0)))
            np.savez_compressed(OUT/f'{t}_f{f}_{mouse}.npz',scores=vals,truth=truth,pred=pred)
            print(t,mouse,float((vals-base).mean()),flush=True)
    for t,pair in rows.items():
        a,b=np.mean(pair,axis=0)
        (OUT/f'{t}_f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=45)),indent=2))

def queue():
    OUT.mkdir(exist_ok=True)
    (OUT/'NOTES.md').write_text('At most 2048 preselected directed image pairs per block, allocated from the four most competitive output glyphs and six likeliest true glyphs per row. Use posterior mass and expected-reward gap, without trial labels or cache membership. Official CPU OCF supplies those cell values. Compare against the forest decision at unchanged temperatures. Confirm each task only on >= +0.25 on both discovery folds. Same fit and windows as exp40.\n')
    tasks=['t2','t3']
    for f in range(4):
        if not launch(['scripts/exp45_targeted_exact.py','--fold',str(f),'--tasks',*tasks],OUT/f'f{f}.log'):
            return
        if f==1:
            tasks=[t for t in tasks if min(json.loads((OUT/f'{t}_f{i}.json').read_text())['delta_mean'] for i in (0,1))>=.25]
            if not tasks: break
    (OUT/'finished').touch()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fold',type=int);p.add_argument('--tasks',nargs='+')
    a=p.parse_args()
    if a.fold is None: queue()
    else: run(a.fold,a.tasks)
