"""Shrink glyph-specific residuals of the image-pair OCF model."""
import argparse
import json
import numpy as np
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import prepare_stimuli,read_recording,latency_features
from scripts.exp35_residual_metric import view
from scripts.supervise_exp32 import RUNS
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def observations(ids,path):
    lookup=np.full(2748,-1,dtype=int)
    lookup[ids]=np.arange(len(ids))
    with np.load(path) as z:
        gi,gj,y=[z[k] for k in ('i','j','v')]
    keep=(lookup[gi]>=0)&(lookup[gj]>=0)&(gi!=gj)
    return lookup[gi[keep]],lookup[gj[keep]],y[keep]


def calibrator(ids,u,out,fold):
    dest=out/f'correction_f{fold}.npz'
    if dest.exists():
        with np.load(dest) as z:
            return {k:z[k] for k in z.files}
    i,j,y=observations(ids,RUNS/'exp30_crossfit_noise'/'exact_pairs.npz')
    n=len(ids)
    resid=y-u[i,j]
    wi=np.bincount(i,minlength=n)
    wj=np.bincount(j,minlength=n)
    bi=np.zeros(n)
    bj=np.zeros(n)
    for _ in range(12):
        bi=np.bincount(i,weights=resid-bj[j],minlength=n)/(wi+24)
        bj=np.bincount(j,weights=resid-bi[i],minlength=n)/(wj+24)
    centered=resid-bi[i]-bj[j]
    rng=np.random.default_rng(43)
    left=rng.normal(0,.3,(n,8))
    right=rng.normal(0,.3,(n,8))
    iorder=np.argsort(i); jorder=np.argsort(j)
    ioff=np.r_[0,np.cumsum(wi)]; joff=np.r_[0,np.cumsum(wj)]
    ridge=25*np.eye(8)
    for _ in range(10):
        for node in range(n):
            ix=iorder[ioff[node]:ioff[node+1]]
            bank=right[j[ix]]
            left[node]=np.linalg.solve(bank.T@bank+ridge,bank.T@centered[ix])
        for node in range(n):
            ix=jorder[joff[node]:joff[node+1]]
            bank=left[i[ix]]
            right[node]=np.linalg.solve(bank.T@bank+ridge,bank.T@centered[ix])
    coeff=dict(bi=bi.astype('f'),bj=bj.astype('f'),left=left.astype('f'),right=right.astype('f'))
    np.savez_compressed(dest,**coeff)
    # These exact image-pair labels postdate, and exclude, the calibration pairs.
    ii,jj,v=observations(ids,RUNS/'exp31_t3'/'exact_pairs.npz')
    keys=np.minimum(i,j)*n+np.maximum(i,j)
    held=~np.isin(np.minimum(ii,jj)*n+np.maximum(ii,jj),keys)
    ii,jj,v=ii[held],jj[held],v[held]
    pred=u[ii,jj]
    biased=pred+bi[ii]+bj[jj]
    refined=biased+np.sum(left[ii]*right[jj],axis=1)
    (out/f'held_pairs_f{fold}.json').write_text(json.dumps(dict(n=len(v),base_mae=float(np.abs(pred-v).mean()),
        bias_mae=float(np.abs(biased-v).mean()),factor_mae=float(np.abs(refined-v).mean())),indent=2))
    return coeff


def run(fold,tasks,arms):
    paths=load_paths()
    out=RUNS/'exp43_matrix_completion'
    pics=np.load(paths.official/'train/pictures.npz')['images']
    pix=((pics>=128)*255).astype('B')
    sp=make_fold_splits(pics,seed=0)[fold]
    ids=sp.seen_targets
    assert len(ids)==2408 and len(sp.unseen_targets)==340 and 3*len(ids)==7224
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{fold}.npy',mmap_mode='r')
    coef=calibrator(ids,u,out,fold)
    bias=u+coef['bi'][:,None]+coef['bj'][None,:]
    mf=bias+np.clip(coef['left']@coef['right'].T,-6,6)
    np.fill_diagonal(bias,100)
    np.fill_diagonal(mf,100)
    utility={'bias':bias,'factor':mf}
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    entries=json.loads((paths.official/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp40_expected_utility'/'exact_pairs.npz')
    memo.path=out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    rows={(t,a):[] for t in tasks for a in arms}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(paths.official,next(e for e in entries if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,n)))[0][ids] for n in [*sp.train_sessions,sp.heldout_session]]
        train=[x[:,:3] for x in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit=[latency_features(x,p) for x,p in zip(train,profiles)]
        for task in tasks:
            temps=.20 if task=='t2' else .36
            obs=[(None,latency_features(raw[-1],np.mean(profiles,0)))] if task=='t2' else [
                 (si,latency_features(x[:,3:4],p)) for si,(x,p) in enumerate(zip(raw[:3],profiles))]
            chosen={a:[] for a in arms}
            for si,q in obs:
                probs=posterior(view(fit,q,kernel,si)[2],temps)
                for arm in arms:
                    chosen[arm].extend(ids[np.argmax(probs@utility[arm].T,axis=1)])
            root,arm=('exp40_expected_utility','sharp') if task=='t2' else ('exp40_fixed_t3','fixed36')
            with np.load(RUNS/root/f'{task}_{arm}_f{fold}_{mouse}.npz') as z:
                truth=z['truth']; base=z['scores']
            for arm,pred in chosen.items():
                score=eval_ocf_closed_bank(np.asarray(pred),truth,pix,memo,n_workers=6)
                rows[task,arm].append((score.reshape(-1,len(ids)).mean(0),base.reshape(-1,len(ids)).mean(0)))
                np.savez_compressed(out/f'{task}_{arm}_f{fold}_{mouse}.npz',pred=pred,truth=truth,scores=score)
                print(task,mouse,arm,round(float((score-base).mean()),3),flush=True)
    for (task,arm),items in rows.items():
        a,b=np.mean(items,axis=0)
        (out/f'{task}_{arm}_f{fold}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),
            **paired_sample_bootstrap_z(a,b,seed=43+fold)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,required=True)
    p.add_argument('--tasks',nargs='+',required=True)
    p.add_argument('--arms',nargs='+',required=True)
    a=p.parse_args()
    run(a.fold,a.tasks,a.arms)
