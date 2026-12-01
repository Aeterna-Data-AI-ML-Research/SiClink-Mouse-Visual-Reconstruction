"""Ten full-fold ablations on the temporal component of the shipped decoder."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve
from scripts.exp32_gaussian import signed_templates, add_evidence
from scripts.exp32_expected_ocf import posterior
from scripts.exp50_temporal_filters import project, time_bank, time_components, score_time
from scripts.exp32_promoted import read_recording, prepare_stimuli
from scripts.exp35_residual_metric import view
from scripts.exp40_portable import corrected_utility
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import load_paths
from siclink.validation import make_fold_splits
from siclink.paired_gate import paired_sample_bootstrap_z

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'runs'
OUT=RUNS/'exp62_research'
ARMS=('oas','neuron_blocks','day_drift','student_noise','class_variance',
      'signal_subspace','reliability','source_geometry','kernel_prior','compress_counts')

def alternative_time(days, filters, query, kernel, session, arm):
    if arm=='compress_counts':
        # Smooth temporal bins are weighted counts. Compress them before projection.
        days=[np.sqrt(x+.125) for x in days]
        query=np.sqrt(query+.125)
    xs=[project(x,filters) for x in days]
    obs=project(query,filters)
    means=[]; covs=[]; variances=[]
    for x in xs:
        m=x.mean(1)
        means.append(m-m.mean(0))
        e=x-m[:,None]
        variances.append((e**2).sum(1)/(x.shape[1]-1))
        flat=e.reshape(-1,e.shape[-1])
        if arm=='student_noise':
            scale=np.maximum(np.mean(flat**2,axis=0),1e-6)
            radius=np.mean(flat**2/scale,axis=1)
            weight=1/(.5+radius)
            flat=flat*np.sqrt(weight/weight.mean())[:,None]
        covs.append(flat.T@flat/(len(m)*(x.shape[1]-1)))
    weights=np.ones(len(xs))/len(xs)
    if arm=='source_geometry':
        v=obs.mean(1).var(0)
        target=v/np.maximum(v.mean(),1e-6)
        profiles=np.stack([m.var(0) for m in means])
        profiles/=np.maximum(profiles.mean(1,keepdims=True),1e-6)
        loss=np.mean((np.log(.1+profiles)-np.log(.1+target))**2,axis=1)
        w=np.exp(-4*(loss-loss.min()))
        weights=.25/len(xs)+.75*w/w.sum()
    if session is not None:
        weights*=.5
        weights[session]+=.5
    m=np.tensordot(weights,means,1)
    c=np.tensordot(weights,covs,1)
    smooth=signed_templates(m,kernel)[0]
    template=.75*smooth+.25*m
    q=obs.mean(1)
    q=q-(q.mean(0) if session is None else xs[session].mean((0,1)))
    eye=np.eye(len(c))
    diag=np.diag(c.diagonal())
    noise=.55*c+.45*diag+max(.025,.2*np.median(c.diagonal()))*eye
    if arm=='oas':
        n=sum(len(x)*(x.shape[1]-1) for x in xs)
        mu=np.trace(c)/len(c)
        alpha=np.mean(c*c)
        shrink=min(1.,(alpha+mu**2)/max((n+1)*(alpha-mu**2/len(c)),1e-12))
        noise=(1-shrink)*c+(shrink*mu+.025)*eye
    elif arm=='neuron_blocks':
        block=np.arange(len(c))//3
        noise=.35*c+.40*c*(block[:,None]==block)+.25*diag+.025*eye
    elif arm=='day_drift':
        drift=np.concatenate([v-m for v in means])
        noise+=query.shape[1]*.6*(drift.T@drift)/len(drift)
    elif arm=='signal_subspace':
        s=m.T@m/len(m)
        rank=min(48,len(c))
        val,vec=eigh(s,noise,subset_by_index=[len(c)-rank,len(c)-1])
        gain=np.sqrt(np.maximum(val,0)/(np.maximum(val,0)+.1))
        return ((q@vec)*gain)@((template@vec)*gain).T
    elif arm=='reliability':
        sig=np.var(m,axis=0)
        reliability=np.sqrt(np.maximum(sig-.25*c.diagonal()/xs[0].shape[1],.002)/
                            np.maximum(sig+.35*c.diagonal(),.002))
        template=template*reliability
        q=q*reliability
    elif arm=='kernel_prior':
        # Empirical Bayes: choose the smoothing weight by independent source repeats.
        raw=xs[0][:,0]-xs[0][:,0].mean(0)
        held=xs[0][:,1:].mean(1); held-=held.mean(0)
        for x in xs[1:]:
            raw+=x[:,0]-x[:,0].mean(0)
            y=x[:,1:].mean(1); held+=y-y.mean(0)
        raw/=len(xs); held/=len(xs)
        diff=signed_templates(raw,kernel)[0]-raw
        a=np.clip(np.sum((held-raw)*diff,axis=0)/(np.sum(diff*diff,axis=0)+1e-5),0,1)
        template=m+(.25*.75+.75*a)*(smooth-m)
    score=q@solve(noise,template.T,assume_a='pos')
    if arm=='class_variance':
        var=np.tensordot(weights,variances,1)
        var=.85*c.diagonal()+.15*var+.025
        inv=1/var
        hetero=q@(template*inv).T-.5*q**2@inv.T
        shared=q@(template/(c.diagonal()+.025)).T
        score+=.5*(hetero-shared)
    return score

def run(f,arms_by_task):
    root=load_paths().official
    images=np.load(root/'train/pictures.npz')['images']
    pixels=((images>=128)*255).astype('B')
    sp=make_fold_splits(images,seed=0)[f]; ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),3*len(ids))==(340,2408,7224)
    kernel,_=prepare_stimuli(pixels[ids],pixels[sp.unseen_targets])
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z: single=corrected_utility(u,dict(z))
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp50_reliable_time'/'pairs.npz')
    memo.path=OUT/f'pairs_f{f}.npz'
    if memo.path.exists():memo.load()
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        train=[x[:,:3] for x in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        pairs=[time_bank(x,p) for x,p in zip(train,profiles)]
        fit=[x for x,y in pairs]; days=[y for x,y in pairs]
        for t,arms in arms_by_task.items():
            coef,temp,utility=(.75,.20,u) if t=='t2' else (.35,.36,single)
            filters=time_components(days,t)
            obs=[(None,time_bank(raw[-1],np.mean(profiles,0)))] if t=='t2' else [(j,time_bank(x[:,3:4],p)) for j,(x,p) in enumerate(zip(raw[:3],profiles))]
            decisions={a:[] for a in ['control',*arms]}
            for j,(q,y) in obs:
                l=view(fit,q,kernel,j)[2]
                for a in decisions:
                    aux=score_time(days,filters,y,kernel,j) if a=='control' else alternative_time(days,filters,y,kernel,j,a)
                    pred=np.argmax(posterior(add_evidence(l,aux,coef),temp)@utility.T,axis=1)
                    decisions[a].extend(ids[pred])
            with np.load(RUNS/'exp50_reliable_time'/f'{t}_{coef:.2f}_f{f}_{mouse}.npz') as z:
                np.testing.assert_array_equal(decisions.pop('control'),z['pred']);truth=z['truth'];base=z['scores']
            for arm,pred in decisions.items():
                path=OUT/f'{t}_{arm}_f{f}_{mouse}.npz'
                if path.exists():continue
                score=eval_ocf_closed_bank(pred,truth,pixels,memo,n_workers=6)
                np.savez_compressed(path,truth=truth,pred=pred,scores=score,base=base)
            print(f,t,mouse,'scored',flush=True)
    for t,arms in arms_by_task.items():
        for a in arms:
            rows=[]
            for mouse in ('mice1','mice2'):
                with np.load(OUT/f'{t}_{a}_f{f}_{mouse}.npz') as z:
                    rows.append([z[k].reshape(-1,len(ids)).mean(0) for k in ('scores','base')])
            x,y=np.mean(rows,0)
            (OUT/f'{t}_{a}_f{f}.json').write_text(json.dumps(dict(ocf=float(x.mean()),base=float(y.mean()),**paired_sample_bootstrap_z(x,y,seed=62+f)),indent=2))

def main():
    # Exercise all ten estimators on real demo glyphs and count data before full CV.
    from siclink.exp28_krr_assign.baseline import load_block
    root=load_paths().demo
    block=load_block(root/'train/mice1/session1.npz',134,[(i,i+1) for i in range(24)])
    raw=block['X'].reshape(-1,134,24)[:,:8]
    # The tiny demo has one trial per glyph. Interleave its bins for a shape smoke test.
    part=raw.reshape(len(raw),8,8,3).transpose(0,3,1,2)
    demo=[np.roll(part,i,axis=3) for i in range(3)]
    n=len(part)
    glyph=np.load(root/'train/pictures.npz')['images'][block['y']]
    k=np.exp(-np.mean((glyph[:,None].astype('f')-glyph[None,:])**2,axis=(2,3))/65536)
    kernel={'K_tt':k,'K_ct':k,'K_inv':np.linalg.inv(k+np.eye(n))}
    for arm in ARMS:
        z=alternative_time(demo,time_components(demo,'t3'),demo[0][:,:1],kernel,0,arm)
        assert z.shape==(n,n) and np.isfinite(z).all()
    for f in (0,1):run(f,{t:ARMS for t in ('t2','t3')})
    picks={}
    for t in ('t2','t3'):
        gains={a:min(json.loads((OUT/f'{t}_{a}_f{i}.json').read_text())['delta_mean'] for i in (0,1)) for a in ARMS}
        best=max(gains,key=gains.get)
        if gains[best]>=.30:picks[t]=[best]
    (OUT/'selection.json').write_text(json.dumps(picks,indent=2))
    if picks:
        for f in (2,3):run(f,picks)
    (OUT/'finished').touch()
if __name__=='__main__':main()
