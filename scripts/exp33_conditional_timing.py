"""Test within-window spike timing beyond the frozen latency-corrected decoder."""
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import solve

from scripts.exp32_day_mixture import evidence
from scripts.exp32_gaussian import GaussianEncoder,add_evidence,signed_templates
from scripts.exp32_latency import align,WINDOWS
from scripts.exp32_promoted import read_recording,prepare_stimuli
from scripts.run_exp29_gain39_timing import gain_ll
from scripts.supervise_exp32 import RUNS
from siclink.exp28_krr_assign.features import assign,krr,reliability
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def rate_and_timing(raw,profile,fraction=None):
    shape=raw.shape
    flat=raw.reshape(-1,*shape[-2:])
    aligned,post=align(flat,profile)
    count=aligned.reshape(len(flat),shape[-2],len(WINDOWS))
    first=np.zeros_like(count)
    for i,shift in enumerate(range(-2,3)):
        for j,(a,b) in enumerate(WINDOWS):
            # Fractional midpoint for odd-length windows splits central-bin mass equally.
            half=(b-a)//2
            cols=np.clip(np.arange(a,a+half)+shift,0,24)
            x=flat[:,:,cols].sum(2)
            if (b-a)%2:
                x=x+.5*flat[:,:,np.clip(a+half+shift,0,24)]
            first[:,:,j]+=x*post[:,i,None]
    if fraction is None:
        fraction=(first.sum(0)+2)/(count.sum(0)+4)
    frac=np.clip(fraction,.05,.95)
    # A standardized binomial residual summarizes timing conditional on spike count.
    t=(first-count*frac)/np.sqrt(.35+count*frac*(1-frac))
    return aligned.reshape(*shape[:2],-1),t.reshape(*shape[:2],-1),fraction


class TimeEvidence:
    def __init__(self,trials,kernel):
        self.kernel=kernel
        self.centers=[x.mean((0,1)) for x in trials]
        self.scales=[np.maximum(x.mean(1).std(0),.04) for x in trials]
        self.means=[]
        cov=[]
        for t,c,s in zip(trials,self.centers,self.scales):
            z=(t-c)/s
            m=z.mean(1)
            self.means.append(m)
            noise=(z-m[:,None]).reshape(-1,z.shape[-1])
            cov.append(noise.T@noise/(len(z)*(z.shape[1]-1)))
        self.covs=cov
        self.pool=np.mean(self.means,0)
        self.pooled=signed_templates(self.pool,kernel)[0]

    def score(self,obs,session):
        if session is None:
            t=obs.mean(1)
            s=np.sqrt(np.maximum(t.var(0)+obs.var(1,ddof=1).mean(0)*(1/3-1/obs.shape[1]),.04**2))
            q=(t-t.mean(0))/s
            template=.75*self.pooled+.25*self.pool
            cov=np.mean(self.covs,axis=0)
        else:
            q=(obs.mean(1)-self.centers[session])/self.scales[session]
            own=signed_templates(self.means[session],self.kernel)[0]
            template=.5*(own+self.pooled)
            cov=.5*(self.covs[session]+np.mean(self.covs,axis=0))
        cov=.5*cov+.5*np.diag(np.maximum(np.diag(cov),.1))+.05*np.eye(len(cov))
        return q@solve(cov,template.T,assume_a='pos')


def evaluate(fold,tasks,method="timing"):
    paths=load_paths()
    out=RUNS/{'timing':'exp33_conditional_timing','states':'exp34_gain_states','learned':'exp35_residual_metric'}[method]
    out.mkdir(exist_ok=True)
    pics=np.load(paths.official/'train/pictures.npz')['images']
    pix=((pics>=128)*255).astype('B')
    s=make_fold_splits(pics,seed=0)[fold]
    ids,unknown=s.seen_targets,s.unseen_targets
    assert (len(unknown),len(ids),3*len(ids))==(340,2408,7224)
    kernel,atlas=prepare_stimuli(pix[ids],pix[unknown])
    entries=json.loads((paths.official/'catalog.json').read_text())['blocks']
    refroot=RUNS/'exp32_challenger'
    memo=ExactPairOCFMemo(RUNS/'exp32_closed'/'exact_pairs.npz')
    for d in ('exp32_confirm','exp32_refined','exp32_state','exp32_challenger'):
        source=RUNS/d/'exact_pairs.npz'
        if source.exists():
            memo._dict.update(ExactPairOCFMemo(source)._dict)
    overall={t:[] for t in tasks}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(paths.official,next(e for e in entries if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,day)))[0][ids] for day in [*s.train_sessions,s.heldout_session]]
        fit=[x[:,:3] for x in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in fit]
        a=[rate_and_timing(x,p) for x,p in zip(fit,profiles)]
        rates,times,frac=zip(*a)
        if method=='timing':
            extras=TimeEvidence(times,kernel)
        elif method=='learned':
            import torch
            from scripts.exp35_residual_metric import FittedMetric
            learned={}
            for t in tasks:
                torch.manual_seed(35)
                learned[t]=FittedMetric(list(rates),kernel,t,out/f'{t}_f{fold}_{mouse}')
        else:
            from scripts.exp34_gain_states import GainStates
            extras=GainStates(rates,kernel)
        gaussian=GaussianEncoder(rates,kernel)
        m=[x.mean(1) for x in rates]
        g=[v.mean(0) for v in m]
        pool=krr(np.mean([v/np.maximum(z,.001) for v,z in zip(m,g)],0),kernel)[0]
        groups={}
        if 't2' in tasks:
            held,time,_=rate_and_timing(raw[-1],np.mean(profiles,axis=0))
            cnt=held.sum(1)
            mean=np.mean(m,axis=0)
            pred=.75*krr(mean,kernel)[0]+.25*mean
            pred*=np.clip((cnt.mean(0)/4+.001)/(pred.mean(0)+.001),.25,4)
            w=reliability(mean,np.mean([x[:,0] for x in rates],0),kernel,power=.75)
            l=add_evidence(gain_ll(cnt,pred,w),evidence(rates,held,kernel,w))
            if method=='learned':
                decision=learned['t2'].decision(rates,held,None,l)
            elif method=='timing':
                decision=add_evidence(l,extras.score(time,None),.35)
            else:
                decision=l+.5*extras.correction(held,pred,w)
            groups['t2']=(assign(decision),np.arange(len(ids)))
        if 't3' in tasks:
            pred=[]
            for i in range(3):
                obs,time,_=rate_and_timing(raw[i][:,3:4],profiles[i],frac[i])
                r=.5*(krr(m[i],kernel)[0]+pool*g[i])
                w=reliability(m[i],rates[i][:,0],kernel,power=.5)
                l=add_evidence(gain_ll(obs[:,0],r,w),gaussian.likelihood(obs,i,False,w))
                if method=='learned':
                    decision=learned['t3'].decision(rates,obs,i,l)
                elif method=='timing':
                    decision=add_evidence(l,extras.score(time,i),.35)
                else:
                    decision=l+.5*extras.correction(obs,r,w)
                pred.extend(atlas.choose(decision))
            groups['t3']=(np.asarray(pred),np.tile(np.arange(len(ids)),3))
        for task,(pred,truth) in groups.items():
            bank=atlas.bank() if task=='t3' else pix[ids]
            # Translate local seen IDs into the global official image-ID namespace.
            extra=bank[len(ids):]
            global_bank=np.concatenate([pix,extra]) if len(extra) else pix
            gp=np.empty_like(pred)
            mask=pred<len(ids)
            gp[mask]=ids[pred[mask]]
            gp[~mask]=len(pix)+pred[~mask]-len(ids)
            key=hashlib.blake2b(extra.tobytes(),digest_size=6).hexdigest()
            cache=ExactPairOCFMemo(out/f'pairs_{task}_{mi}_{fold}_{key}.npz')
            cache._dict.update(memo._dict)
            scores=eval_ocf_closed_bank(gp,ids[truth],global_bank,cache,n_workers=6)
            with np.load(refroot/f'{task}_latency_combo_f{fold}.npz') as ref:
                assert np.array_equal(ref[f'truth{mi}'],ids[truth])
                original=ref[f'scores{mi}']
            a=scores.reshape(-1,len(ids)).mean(0)
            b=original.reshape(-1,len(ids)).mean(0)
            overall[task].append((a,b))
            print(fold,task,mouse,round(float(a.mean()-b.mean()),4),flush=True)
    for task,pairs in overall.items():
        a,b=np.mean(np.array(pairs),axis=0)
        res=dict(ocf=float(a.mean()),baseline=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=33+fold))
        (out/f'{task}_f{fold}.json').write_text(json.dumps(res,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,required=True)
    p.add_argument('--tasks',nargs='+',choices=['t2','t3'],required=True)
    p.add_argument('--method',choices=['timing','states','learned'],default='timing')
    args=p.parse_args()
    evaluate(args.fold,args.tasks,args.method)
