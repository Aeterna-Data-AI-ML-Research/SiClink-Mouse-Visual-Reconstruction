"""Unseen-character decoding using population coordinates shared across recording blocks."""
import argparse
import json
import numpy as np
from scipy.linalg import eigh,solve

from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import GaussianEncoder,add_evidence,signed_templates
from scripts.exp32_promoted import read_recording,latency_features,refine_unseen
from scripts.run_exp32_overnight import make_kernel,rich_features
from scripts.run_exp29_gain39_timing import gain_ll
from scripts.supervise_exp32 import RUNS
from siclink.exp28_krr_assign.features import assign,krr,reliability
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def centered(x):
    a=x-x.mean(1,keepdims=True)
    a-=a.mean(0)
    return a/max(float(np.median(a.std(1))),1e-8)


def shared_space(anchors,queries,kernel):
    n=len(anchors[0])
    smoother=np.zeros((n,n),dtype='d')
    blocks=[]
    for anchor,query in zip(anchors,queries):
        center=anchor.mean(0)
        scale=np.maximum(anchor.std(0),.10)
        x=(anchor-center)/scale
        q=(query-center)/scale
        coef=solve(x.T@x+len(x)*.8*np.eye(x.shape[1]),x.T,assume_a='pos')
        h=x@coef
        smoother+=h
        blocks.append((h,coef,q))
    rank=min(48,n-1)
    val,latent=eigh(smoother/len(blocks),subset_by_index=(n-rank,n-1))
    latent=latent*np.sqrt(n)
    candidate=signed_templates(latent,kernel)[1]
    held=[]; measure=[]
    for h,coef,q in blocks:
        diag=h.diagonal()[:,None]
        oof=(h@latent-diag*latent)/np.maximum(1-diag,.1)
        proj=q@(coef@latent)
        # Match the dispersion of latent axes between fitted stimuli and new queries.
        std=np.maximum(oof.std(0),.08)
        held.append(oof/std)
        measure.append(proj/std)
    direct=[centered(q@candidate.T) for q in measure]
    links={}
    for i,x in enumerate(measure):
        for j in range(i):
            drift=held[i]-held[j]
            cov=drift.T@drift/n
            prec=solve(.65*cov+.35*np.diag(np.maximum(cov.diagonal(),.1))+.10*np.eye(rank),
                       measure[j].T,assume_a='pos')
            match=x@prec
            links[i,j]=posterior(match,.34)
            links[j,i]=links[i,j].T/np.maximum(links[i,j].T.sum(1,keepdims=True),1e-12)
    synced={}
    for (i,j),p in links.items():
        paths=[links[i,k]@links[k,j] for k in range(len(blocks)) if k not in (i,j)]
        synced[i,j]=.65*p+.35*np.mean(paths,axis=0)
    return direct,synced


def paired_refine(counts,rates,w,extra,bonus):
    score=[add_evidence(gain_ll(x,r,weight),g,1.5) for x,r,weight,g in zip(counts,rates,w,extra)]
    size=[np.median((l-l.mean(1,keepdims=True)).std(1)) for l in score]
    a=[assign(l+b*s) for l,b,s in zip(score,bonus,size)]
    for _ in range(20):
        changed=0
        for i in range(len(a)):
            empirical=np.zeros_like(rates[i])
            for j in range(len(a)):
                if j==i:
                    continue
                temp=np.empty_like(rates[i])
                temp[a[j]]=counts[j]/4
                empirical+=temp*((counts[i].mean(0)+.001)/(counts[j].mean(0)+.001))
            r=.8*rates[i]+.2*empirical/(len(a)-1)
            updated=assign(add_evidence(gain_ll(counts[i],r,w[i]),extra[i],1.5)+bonus[i]*size[i])
            changed+=np.count_nonzero(updated!=a[i])
            a[i]=updated
        if not changed:
            break
    return a


def evaluate(fold):
    p=load_paths()
    out=RUNS/'exp36_multiset'
    rawpics=np.load(p.official/'train/pictures.npz')['images']
    pix=((rawpics>=128)*255).astype('B')
    canonical=make_fold_splits(rawpics,seed=0)
    if fold<2:
        s=canonical[fold]
        ids,u=s.seen_targets,s.unseen_targets
        names=s.train_sessions
        nr=3
    else:
        pool=np.setdiff1d(np.arange(len(pix)),np.concatenate([s.unseen_targets for s in canonical]))
        reserved=np.random.default_rng(3205).permutation(pool)
        # The first 680 remaining glyphs belong to the earlier transfer test.
        u=reserved[680+340*(fold-2):680+340*(fold-1)]
        ids=np.setdiff1d(np.arange(len(pix)),u)
        names=['session1','session2','session3','session4']
        nr=4
    assert (len(ids),len(u))==(2408,340)
    kernel=make_kernel(rich_features(pix.astype('f')/255),ids,u)
    entries=json.loads((p.official/'catalog.json').read_text())['blocks']
    stats=[]
    anchors=[];queries=[];ll=[];truth=[]
    for mi,mouse in enumerate(['mice1','mice2']):
        fit=[]; observed=[]
        for si,name in enumerate(names):
            entry=next(e for e in entries if e['split']=='train' and (e['mouse'],e['session'])==(mouse,name))
            raw=read_recording(p.official,entry)[0]
            source=raw[ids,:nr]
            order=np.random.default_rng(3200+100*fold+10*mi+si).permutation(len(u))
            profile=source.reshape(-1,*source.shape[-2:]).mean(0)
            fit.append(latency_features(source,profile))
            observed.append(latency_features(raw[u[order]],profile))
            truth.append(u[order])
        gaussian=GaussianEncoder(fit,kernel)
        means=[x.mean(1) for x in fit]
        gains=[m.mean(0) for m in means]
        pool=krr(np.mean([m/np.maximum(g,.001) for m,g in zip(means,gains)],axis=0),kernel)[1]
        weights=[reliability(m,x[:,0],kernel,power=.5) for m,x in zip(means,fit)]
        rates=[.5*(krr(m,kernel)[1]+pool*g) for m,g in zip(means,gains)]
        extra=[gaussian.likelihood(x,i,True,weights[i]) for i,x in enumerate(observed)]
        counts=[x.sum(1) for x in observed]
        ll.extend([centered(add_evidence(gain_ll(x,r,w),g,1.5)) for x,r,w,g in zip(counts,rates,weights,extra)])
        anchors.extend([(2*np.sqrt(x+.375)).mean(1) for x in fit])
        queries.extend([(2*np.sqrt(x+.375)).mean(1) for x in observed])
        stats.append((counts,rates,weights,extra))
    direct,links=shared_space(anchors,queries,kernel)
    bonus=[]
    for i in range(len(ll)):
        peers=[links[i,j]@ll[j] for j in range(len(ll)) if i!=j]
        bonus.append(.35*direct[i]+.85*np.mean(peers,axis=0))
    memo=ExactPairOCFMemo(RUNS/'exp32_overnight'/'exact_pairs.npz')
    memo.path=out/'pairs.npz'
    if memo.path.exists():
        memo.load()
    deltas=[]; means=[]
    for mi,(counts,rates,w,extra) in enumerate(stats):
        ix=slice(len(names)*mi,len(names)*(mi+1))
        base=refine_unseen(counts,rates,w,extra,4)
        new=paired_refine(counts,rates,w,extra,bonus[ix])
        actual=np.concatenate(truth[ix])
        o=np.argsort(actual.reshape(len(names),len(u)),axis=1)
        sets=[]
        for decision in (base,new):
            score=eval_ocf_closed_bank(u[np.concatenate(decision)],actual,pix,memo,n_workers=6)
            sets.append(np.take_along_axis(score.reshape(len(names),len(u)),o,axis=1).mean(0))
        deltas.append(sets[1]-sets[0])
        means.append([float(v.mean()) for v in sets])
    diff=np.mean(deltas,axis=0)
    res=dict(mouse_means=means,**paired_sample_bootstrap_z(diff,np.zeros_like(diff),seed=36+fold))
    (out/f'f{fold}.json').write_text(json.dumps(res,indent=2))
    print(fold,means,res['delta_mean'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,required=True)
    evaluate(parser.parse_args().fold)
