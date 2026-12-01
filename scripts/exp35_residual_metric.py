"""Learn a residual query/template metric against all glyphs, above the frozen likelihood."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.exp32_day_mixture import evidence
from scripts.exp32_gaussian import GaussianEncoder,add_evidence,signed_templates
from scripts.run_exp29_gain39_timing import gain_ll
from siclink.exp28_krr_assign.features import krr,reliability


def view(fit,query,kernel,session,baseline=True):
    gaussian=GaussianEncoder(fit,kernel)
    means=[x.mean(1) for x in fit]
    z=2*np.sqrt(query+.375)
    if session is None:
        variance=z.mean(1).var(0)+z.var(1,ddof=1).mean(0)*(1/fit[0].shape[1]-1/query.shape[1])
        features=(z.mean(1)-z.mean((0,1)))/np.sqrt(np.maximum(variance,.08**2))
        template=.75*gaussian.kt+.25*gaussian.pooled
        if baseline:
            m=np.mean(means,axis=0)
            rates=.75*krr(m,kernel)[0]+.25*m
            counts=query.sum(1)
            rates*=np.clip((counts.mean(0)/query.shape[1]+.001)/(rates.mean(0)+.001),.25,4)
            w=reliability(m,np.mean([x[:,0] for x in fit],axis=0),kernel,power=.75)
            logits=add_evidence(gain_ll(counts,rates,w),evidence(fit,query,kernel,w))
    else:
        features=(z.mean(1)-gaussian.gains[session])/gaussian.scales[session]
        template=.5*(signed_templates(gaussian.standard[session].mean(1),kernel)[0]+gaussian.kt)
        if baseline:
            gain=[np.maximum(m.mean(0),.001) for m in means]
            pool=krr(np.mean([m/g for m,g in zip(means,gain)],0),kernel)[0]
            rates=.5*(krr(means[session],kernel)[0]+pool*gain[session])
            w=reliability(means[session],fit[session][:,0],kernel,power=.5)
            logits=add_evidence(gain_ll(query[:,0],rates,w),gaussian.likelihood(query,session,False,w))
    return features.astype('f'),template.astype('f'),logits if baseline else None


def normalized(logits):
    x=logits-logits.mean(1,keepdims=True)
    x-=x.mean(0)
    scale=max(float(np.median(x.std(1))),1e-6)
    return x/scale,scale


class ResidualMetric(nn.Module):
    def __init__(self,dim):
        super().__init__()
        def tower():
            return nn.Sequential(nn.Linear(dim,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.18),
                                 nn.Linear(384,128))
        self.query=tower()
        self.template=tower()

    def embed(self,x,tower):
        return F.normalize(tower(x),dim=1)


class FittedMetric:
    def __init__(self,fit,kernel,task,directory):
        assert torch.backends.mps.is_available()
        self.device='mps'
        self.kernel=kernel
        self.model=ResidualMetric(fit[0].shape[-1]).to(self.device)
        params=sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        assert params>=300000 and len(fit[0])==2408
        directory.mkdir(exist_ok=True,parents=True)
        checkpoint=directory/'weights.pt'
        if checkpoint.exists():
            self.model.load_state_dict(torch.load(checkpoint,map_location=self.device,weights_only=True))
            self.model.eval()
            return
        contexts=[]
        def add(train,obs,session):
            q,p,b=view(train,obs,kernel,session)
            b,_=normalized(b)
            contexts.append((torch.tensor(q,device=self.device),torch.tensor(p,device=self.device),
                           torch.tensor(b,dtype=torch.float16,device=self.device)))
        if task=='t2':
            for i,obs in enumerate(fit):
                add(fit[:i]+fit[i+1:],obs,None)
        else:
            for held in range(3):
                train=[np.delete(x,held,axis=1) for x in fit]
                for i,x in enumerate(fit):
                    add(train,x[:,held:held+1],i)
        rng=np.random.default_rng(35)
        opt=torch.optim.AdamW(self.model.parameters(),lr=.00035,weight_decay=.02)
        with (directory/'training.jsonl').open('w') as log:
            log.write(json.dumps(dict(params=params,seed=35,contexts=len(contexts),device=self.device))+'\n')
            for epoch in range(5):
                steps=[]
                for ci in range(len(contexts)):
                    steps.extend((ci,b) for b in np.array_split(rng.permutation(2408),16))
                rng.shuffle(steps)
                losses=[]
                for ci,batch in steps:
                    q,p,fixed=contexts[ci]
                    idx=torch.as_tensor(batch,device=self.device)
                    qv=self.model.embed(q,self.model.query)
                    pv=self.model.embed(p,self.model.template)
                    forward=fixed[idx].float()/.20+4*(qv[idx]@pv.T)
                    reverse=fixed.T[idx].float()/.20+4*(pv[idx]@qv.T)
                    loss=.5*(F.cross_entropy(forward,idx)+F.cross_entropy(reverse,idx))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),2.)
                    opt.step()
                    losses.append(loss.detach())
                v=float(torch.stack(losses).mean().cpu())
                assert np.isfinite(v)
                log.write(json.dumps(dict(epoch=epoch+1,loss=v))+'\n')
                log.flush()
        self.model.eval()
        temp=checkpoint.with_suffix('.tmp')
        torch.save(self.model.state_dict(),temp)
        temp.replace(checkpoint)

    def decision(self,fit,query,session,base):
        q,p,_=view(fit,query,self.kernel,session,False)
        with torch.no_grad():
            a=self.model.embed(torch.tensor(q,device=self.device),self.model.query)
            b=self.model.embed(torch.tensor(p,device=self.device),self.model.template)
            residual=(a@b.T).cpu().numpy()
        # Temper the learned correction by one half at deployment.
        _,scale=normalized(base)
        return base+.5*scale*.20*4*residual
