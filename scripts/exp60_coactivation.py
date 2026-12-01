"""Test repeat-stable second-order population evidence beyond the final temporal decoder."""
import json
import sys
import numpy as np
from scipy.linalg import eigh,solve
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence,signed_templates
from scripts.exp32_promoted import prepare_stimuli,read_recording
from scripts.exp35_residual_metric import view
from scripts.exp40_portable import corrected_utility
from scripts.exp50_temporal_filters import time_bank,time_components,score_time
from scripts.supervise_exp32 import RUNS,launch
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp60_coactivation'
class Coactivation:
    def __init__(self,fit,kernel):
        self.kernel=kernel
        self.center=[];self.scale=[];xs=[]
        for x in fit:
            z=2*np.sqrt(x+.375);mu=z.mean((0,1));sd=np.maximum(z.std((0,1)),.12)
            self.center.append(mu);self.scale.append(sd);xs.append((z-mu)/sd)
        m=np.mean([x.mean(1) for x in xs],0)
        sig=m.T@m/len(m)
        noise=[]
        for x in xs:
            e=(x-x.mean(1,keepdims=True)).reshape(-1,x.shape[-1])
            noise.append(e.T@e/(len(x)*(x.shape[1]-1)))
        cov=np.mean(noise,0)
        cov=.65*cov+.35*np.diag(cov.diagonal())+.12*np.eye(len(cov))
        _,vec=eigh(sig,cov,subset_by_index=(len(cov)-24,len(cov)-1))
        self.vec=vec.astype('f')
        ls=[x@self.vec for x in xs]
        self.ii,self.jj=np.triu_indices(24)
        flat=np.concatenate([l.reshape(-1,24) for l in ls])
        h=self.pairs(flat)
        self.intercept=h.mean(0)
        self.proj=solve(flat.T@flat/len(flat)+.10*np.eye(24),flat.T@(h-self.intercept)/len(flat),assume_a='pos')
        hs=[self.residual(l) for l in ls]
        self.means=[h.mean(1) for h in hs]
        self.covs=[]
        for h in hs:
            e=(h-h.mean(1,keepdims=True)).reshape(-1,h.shape[-1])
            self.covs.append(e.T@e/(len(h)*(h.shape[1]-1)))
    def pairs(self,x):
        z=np.clip(x,-4,4)
        return z[...,self.ii]*z[...,self.jj]
    def residual(self,x):
        return self.pairs(x)-self.intercept-x@self.proj
    def score(self,q,j):
        z=2*np.sqrt(q+.375)
        if j is None:
            raw=(z-z.mean((0,1)))/np.maximum(z.std((0,1)),.12)
            m=np.mean(self.means,0);c=np.mean(self.covs,0)
        else:
            raw=(z-self.center[j])/self.scale[j]
            m=.5*(self.means[j]+np.mean(self.means,0));c=.5*(self.covs[j]+np.mean(self.covs,0))
        q=self.residual(raw@self.vec).mean(1);q-=q.mean(0)
        m-=m.mean(0)
        template=.85*signed_templates(m,self.kernel)[0]+.15*m
        c=.55*c+.45*np.diag(c.diagonal())+.15*np.eye(len(c))
        return q@solve(c,template.T,assume_a='pos')

def run(f,arms):
    root=load_paths().official;img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),len(ids)*3)==(340,2408,7224)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z: single=corrected_utility(u,dict(z))
    entries=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp50_reliable_time'/'pairs.npz');memo.path=OUT/'pairs.npz'
    if memo.path.exists():memo.load()
    results={arm:[] for arm in arms}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in entries if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        train=[a[:,:3] for a in raw[:3]];profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        pairs=[time_bank(x,p) for x,p in zip(train,profiles)];fit=[x for x,y in pairs];days=[y for x,y in pairs]
        mod=Coactivation(fit,kernel)
        for t in sorted(set(t for t,m in arms)):
            filt=time_components(days,t)
            obs=[(None,time_bank(raw[-1],np.mean(profiles,0)))] if t=='t2' else [(i,time_bank(x[:,3:4],p)) for i,(x,p) in enumerate(zip(raw[:3],profiles))]
            coeff,temp,utility=(.75,.2,u) if t=='t2' else (.35,.36,single)
            arm=f'{coeff:.2f}';chosen={m:[] for task,m in arms if task==t};base=[]
            for j,(q,y) in obs:
                l=add_evidence(view(fit,q,kernel,j)[2],score_time(days,filt,y,kernel,j),coeff)
                base.extend(ids[np.argmax(posterior(l,temp)@utility.T,axis=1)])
                other=mod.score(q,j)
                for m in chosen:
                    chosen[m].extend(ids[np.argmax(posterior(add_evidence(l,other,m),temp)@utility.T,axis=1)])
            with np.load(RUNS/'exp50_reliable_time'/f'{t}_{arm}_f{f}_{mouse}.npz') as z:
                np.testing.assert_array_equal(base,z['pred']);truth=z['truth'];ref=z['scores']
            for m,pred in chosen.items():
                scores=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=4)
                results[t,m].append((scores.reshape(-1,len(ids)).mean(0),ref.reshape(-1,len(ids)).mean(0)))
                np.savez_compressed(OUT/f'{t}_{m:.2f}_f{f}_{mouse}.npz',scores=scores,pred=pred,truth=truth)
    for (t,m),pair in results.items():
        a,b=np.mean(pair,axis=0)
        (OUT/f'{t}_{m:.2f}_f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),
            **paired_sample_bootstrap_z(a,b,seed=60)),indent=2))
def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'NOTES.md').write_text('Project aligned spikes to 24 repeat-stable population axes, compute quadratic coactivations per trial, regress away linear evidence and fit a regularized image-conditioned mean for each glyph. Add with likelihood strength 0.15 or 0.35 to the finished temporal model. Full T2 and T3 folds, two mice. Require +0.40 both discovery folds for a reserve check. No change to the packaged notebook without confirmation.\n')
    arms=[(t,m) for t in ('t2','t3') for m in (.15,.35)]
    for f in range(4):
        if not launch(['scripts/exp60_coactivation.py',str(f),*[f'{t}/{m}' for t,m in arms]],OUT/f'f{f}.log'):return
        if f==1:
            nxt=[]
            for task in ('t2','t3'):
                gains={m:min(json.loads((OUT/f'{t}_{m:.2f}_f{i}.json').read_text())['delta_mean'] for i in (0,1)) for t,m in arms if t==task}
                best=max(gains,key=gains.get)
                if gains[best]>=.4:nxt.append((task,best))
            arms=nxt
            if not arms:break
    (OUT/'finished').touch()
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]),[(s.split('/')[0],float(s.split('/')[1])) for s in sys.argv[2:]])
    else:main()
